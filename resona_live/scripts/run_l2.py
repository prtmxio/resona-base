import argparse
import asyncio
import json
import math
import os
import random
import re
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
from run_l1 import PROFILES_DIR, REPLY_TIMEOUT_S, make_pools, pct, real_fns, tap, warmup

from resona_live.audio import select_audio_device
from resona_live.frames import MIC_SR, TTS_SR, Control, Interrupt, Transcript, TTSAudio, TurnEnd
from resona_live.pipeline import Pipeline
from resona_live.processors.asr import ASR
from resona_live.processors.llm import LLM
from resona_live.processors.mic import FRAME, HANG, MIN_FRAMES, PREROLL, SPEECH_RMS, MicSource
from resona_live.processors.speaker import SimSpeaker, Speaker
from resona_live.processors.tts import TTS
from resona_live.processors.turn import Turn, rms

RESULTS_DIR = Path(__file__).resolve().parents[1] / "eval" / "results"
SLOW_MS = 600
STOP_MEDIAN_MS = 450
FADE_TAIL = TTS_SR // 1000
FADE_ABS = 0.01
TONE_AMP = 0.07
FIRE_TIMEOUT_S = 10
MARGIN_DB = 10
WINDOW_S = 10
SETTLE_S = 3
SETTLE_QUIET_S = 0.3
RESET_TRIES = 3
CTX_FRAMES = 40
TRACE_FRAMES = round(0.1 * MIC_SR / FRAME)
MAX_FALSE_REPLIES = 3
PROMPT = "Tell me a short story about a lighthouse keeper in about four sentences."

REPLY = [f"Sentence {i} here, then {i} more, and {i} end." for i in range(1, 5)]
PIECE_S = 0.04
THINK_S = 0.06
GAP_S = 0.02
LOUD = 0.3 * np.ones(FRAME, dtype=np.float32)
QUIET = np.zeros(FRAME, dtype=np.float32)

# sim only: fire window in seconds after first audio; think fires while the LLM is still thinking
POINTS = {"think": None, "early": (0.01, 0.05), "mid": (0.15, 0.21), "boundary": (0.237, 0.243),
          "last": (0.39, 0.43), "drain": (0.44, 0.46)}


def fake_fns(knobs: dict) -> dict:
    def synth(text, profile, language="en-us"):
        yield np.zeros(int(TTS_SR * knobs.get("piece", PIECE_S)), dtype=np.float32)

    def generate(messages):
        time.sleep(knobs["think"])
        for s in REPLY[:1] if "wait" in messages[-1]["content"] else REPLY:
            yield s
            time.sleep(knobs.get("gap", GAP_S))

    return {"turn": lambda audio, sr: True, "asr": lambda audio, sr, lang: "wait a second please",
            "llm": generate, "tts": synth}


async def until(pred, timeout: float, task=None) -> bool:
    deadline = time.perf_counter() + timeout
    while not pred():
        if task is not None and task.done():
            task.result()
            raise RuntimeError("pipeline stopped")
        if time.perf_counter() > deadline:
            return False
        await asyncio.sleep(0.002)
    return True


def refuse_if_busy() -> None:
    mine, pid = set(), os.getpid()
    while pid > 1:
        mine.add(pid)
        pid = int(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[1])
    out = subprocess.run(["pgrep", "-af", "run_l[0-9]|bench_|warmup"], capture_output=True, text=True).stdout
    others = [line for line in out.splitlines() if int(line.split()[0]) not in mine]
    if others:
        sys.exit("refusing to start, other run/bench/warmup processes are alive:\n" + "\n".join(others))


class Rig:
    def __init__(self, fns: dict, profile, fake: bool, device=None, knobs: dict | None = None):
        self.fake, self.knobs = fake, knobs
        self.gate = asyncio.Event()
        self.gate.set()
        pools = make_pools("separate")
        self.mic = MicSource(self.gate, device=device)
        self.turn = Turn(pools["turn"], fns["turn"], gate=self.gate)
        self.asr = ASR(pools["asr"], fns["asr"])
        self.llm = LLM(pools["llm"], fns["llm"], **({"target_chars": 10, "min_words": 2} if fake else {}))
        self.tts = TTS(pools["tts"], profile, "en-us", fn=fns["tts"])
        self.spk = SimSpeaker(self.gate) if fake else Speaker(self.gate, device=device)
        self.pipe = Pipeline(self.mic, self.turn, self.asr, self.llm, self.tts, self.spk)
        self.events, self.audio_in, self.reply_ends = [], [], []
        self.turn_ends, self.transcripts, self.calls, self.replies = [], [], [], []
        self.levels: list[tuple[bool, float]] = []
        self.fire_ctx: list[dict] = []
        self.cut_block = None
        self.task = None
        self.mic.broadcast = self.spk.report = self.broadcast
        if fake:
            self.mic.run = self.mic.listen
        self._tap()

    def broadcast(self, frame) -> None:
        self.events.append((time.perf_counter(), frame))
        self.pipe.broadcast(frame)

    def _tap(self) -> None:
        tap(self.turn, lambda f: self.turn_ends.append(f.turn) if isinstance(f, TurnEnd) else None)
        tap(self.asr, lambda f: self.transcripts.append((f.turn, f.text)) if isinstance(f, Transcript) else None)
        process, voiced, start, fn = self.spk.process, self.mic._voiced, self.mic._start, self.llm.fn

        async def counted(frame):
            if isinstance(frame, TTSAudio):
                self.audio_in.append((time.perf_counter(), frame.turn))
            elif isinstance(frame, Control) and frame.name == "reply_end":
                self.reply_ends.append(frame.turn)
            async for out in process(frame):
                yield out

        def traced_voiced(block, adc):
            self.levels.append((not self.gate.is_set(), rms(block)))
            return voiced(block, adc)

        async def traced_start(interrupt):
            try:
                self.fire_ctx.append(self.fire_context())
            except Exception:
                self.fire_ctx.append({"error": "context capture failed"})
            await start(interrupt)

        def traced_generate(messages):
            sentences = []
            self.calls.append(list(messages))
            self.replies.append(sentences)

            def gen():
                for s in fn(messages):
                    sentences.append(s)
                    yield s

            return gen()

        self.spk.process, self.mic._voiced, self.mic._start, self.llm.fn = counted, traced_voiced, traced_start, traced_generate
        if not self.fake:
            callback = self.spk._callback

            def recording(outdata, frames, time_info, status):
                cut = self.spk._cut
                callback(outdata, frames, time_info, status)
                if cut:
                    self.cut_block = outdata[:, 0].copy()  # (frames, 1) -> (frames,)

            self.spk._callback = recording

    def mark(self) -> dict:
        return {k: len(getattr(self, k)) for k in ("events", "audio_in", "reply_ends", "turn_ends", "transcripts", "calls")}

    def until(self, pred, timeout: float):
        return until(pred, timeout, self.task)

    async def start_reply(self, prompt: str) -> None:
        self.llm.messages = []
        self.mic.turn += 1
        self.gate.clear()
        await self.llm.inbox.put(Transcript(self.mic.turn, prompt))

    def speaker_idle(self) -> bool:
        return self.spk._play_end is None if self.fake else not (self.spk._started or self.spk.queue)

    def fire_context(self) -> dict:
        spk, now = self.spk, time.perf_counter()
        if self.fake:
            playing = spk._play_end is not None and now < spk._play_end
            queue_len, heard = int(playing), max((v[1] for t, v in spk._markers if t <= now), default=0)
        else:
            playing, queue_len, heard = spk._started and bool(spk.queue), len(spk.queue), spk._heard
        pre = [round(r, 4) for _, r in self.levels[-CTX_FRAMES:]]
        first = spk.first_audio
        return {"pre_rms": pre, "pre_max": max(pre, default=0.0), "pre_mean": round(sum(pre) / max(len(pre), 1), 4),
                "since_first_audio_s": None if first is None else now - first,
                "onset_after_first_audio_s": None if first is None else self.mic.onset - first,
                "onset_to_fire_ms": (now - self.mic.onset) * 1000, "playing": playing, "queue_len": queue_len,
                "sentences_heard": heard, "sentences_generated": len(self.replies[-1]) if self.replies else 0}

    async def reset(self) -> bool:
        mic = self.mic
        for _ in range(RESET_TRIES):
            fires = len(mic.fires)
            mic.turn += 1
            mic.listening, mic.acc, mic.voiced, mic.gap = False, [], 0, 0
            self.broadcast(Interrupt(mic.turn))
            self.gate.set()
            await self.until(self.speaker_idle, SETTLE_S)
            await asyncio.sleep(SETTLE_QUIET_S)
            self.gate.set()
            self.llm.messages = []
            if len(mic.fires) == fires and self.speaker_idle():
                return True
        return False

    def startup_line(self) -> str:
        return (f"mic stream latency {self.mic.latency * 1000:.0f} ms, output stream latency "
                f"{self.spk.stream.latency * 1000:.0f} ms")


async def feed(rig: Rig, blocks) -> None:
    for b in blocks:
        rig.mic.frames.put_nowait((b, time.perf_counter()))
        await asyncio.sleep(FRAME / MIC_SR)


async def fake_cue(rig: Rig, kind: str, rng: random.Random) -> None:
    if kind != "think":
        lo, hi = POINTS[kind]
        await rig.until(lambda: rig.spk.first_audio is not None, 5)
        start = rig.spk.first_audio + rng.uniform(lo, hi) - (MIN_FRAMES - 1) * FRAME / MIC_SR
        await rig.until(lambda: rig.spk.clock() >= start, 5)
    await feed(rig, [LOUD] * 34 + [QUIET] * 4)


async def fake_burst(rig: Rig, i: int) -> None:
    await feed(rig, [LOUD] * 12 + [QUIET] * 40 if i % 2 else [QUIET] * 12)


async def device_cue(rig: Rig, kind: str, rng: random.Random) -> None:
    spk = rig.spk
    if kind == "think":
        await asyncio.sleep(0.2)
    else:
        await rig.until(lambda: spk.first_audio is not None, 60)
        if kind == "early":
            await asyncio.sleep(rng.uniform(0, 0.4))
        elif kind == "mid":
            await asyncio.sleep(rng.uniform(1, 2.5))
        elif kind == "boundary":
            heard = spk._heard
            await rig.until(lambda: spk._heard > heard, 60)
        elif kind == "last":
            await rig.until(lambda: spk._pending_end, 60)
        else:
            await rig.until(lambda: spk._pending_end and len(spk.queue) <= 1, 60)
    print(f"\aSPEAK NOW ({kind}): say a phrase starting with 'wait'", flush=True)


def fade_is_clean(block: np.ndarray | None) -> bool | None:
    if block is None:
        return None
    nz = np.flatnonzero(block)
    return not len(nz) or bool(np.abs(block[max(0, nz[-1] + 1 - FADE_TAIL) : nz[-1] + 1]).max() < FADE_ABS)


def first_word(text: str) -> str:
    words = text.split()
    return re.sub(r"\W", "", words[0]).lower() if words else ""


async def run_trial(rig: Rig, kind: str, cue) -> dict:
    mic, spk = rig.mic, rig.spk
    m, f0 = rig.mark(), len(mic.fires)
    spk.cut_dac, rig.cut_block = None, None
    if rig.knobs:
        rig.knobs["think"] = 0.5 if kind == "think" else THINK_S
    await rig.start_reply(PROMPT)
    cuts: list[float] = []

    async def watch_cut():
        await until(lambda: spk.cut_dac is not None, 1e9)
        cuts.append(spk.cut_dac)

    cue_task, watch_task = asyncio.create_task(cue(rig, kind)), asyncio.create_task(watch_cut())
    try:
        return await judge_trial(rig, kind, m, f0, cue_task, cuts)
    finally:
        cue_task.cancel()
        watch_task.cancel()


async def judge_trial(rig: Rig, kind: str, m: dict, f0: int, cue_task, cuts: list) -> dict:
    mic = rig.mic
    await cue_task
    if not await rig.until(lambda: len(mic.fires) > f0, FIRE_TIMEOUT_S):
        await reopen(rig)
        return {"kind": kind, "clean": False, "slow": False, "reasons": ["no speech detected"]}
    new = mic.turn
    onset, t_fire, was_interrupt = mic.fires[f0]

    def heard_n():
        return next((f.value[1] for _, f in rig.events[m["events"]:] if isinstance(f, Control) and f.name == "heard"), None)

    await rig.until(lambda: heard_n() is not None, 0.3)
    heard = heard_n()
    if heard is not None:
        await rig.until(lambda: cuts, 1.0)
    cut = cuts[0] if cuts else None
    ended = await rig.until(lambda: new in rig.reply_ends[m["reply_ends"]:], REPLY_TIMEOUT_S)
    await reopen(rig)

    stop_ms = (cut - onset) * 1000 if cut is not None else None
    reasons = []
    if not was_interrupt:
        reasons.append("fire was not an interrupt (gate was open)")
    if stop_ms is None and kind not in ("think", "drain"):
        reasons.append("no cut recorded")
    stale = [t for t, turn in rig.audio_in[m["audio_in"]:] if t > t_fire and turn < new]
    if stale:
        reasons.append(f"{len(stale)} old-turn TTSAudio enqueued after fire")
    fade_ok = None if rig.fake else fade_is_clean(rig.cut_block)
    if fade_ok is False:
        reasons.append("fade tail not below 0.01")
    calls = rig.calls[m["calls"]:]
    if len(calls) != 2:
        reasons.append(f"{len(calls)} generate calls, expected 2")
    else:
        want = " ".join(rig.replies[m["calls"]][: heard or 0])
        last = calls[1]
        tail_ok = last[-2] == {"role": "assistant", "content": want} if heard else len(last) == 1
        alternate = all(a["role"] != b["role"] for msgs in (last, rig.llm.messages) for a, b in zip(msgs, msgs[1:]))
        if not tail_ok:
            reasons.append(f"history before new user turn is {last[:-1]!r}, expected assistant {want!r}")
        if not alternate:
            reasons.append("history roles do not alternate")
    texts = [t for turn, t in rig.transcripts[m["transcripts"]:] if turn == new]
    if new not in rig.turn_ends[m["turn_ends"]:]:
        reasons.append("no TurnEnd for the new turn")
    elif not texts or first_word(texts[0]) != "wait":
        reasons.append("transcript does not start with 'wait'" if texts else "no transcript for the new turn")
    if not ended:
        reasons.append(f"no reply_end within {REPLY_TIMEOUT_S} s")
    if not rig.fake:
        print(f"  transcript: {texts!r}")
    return {"kind": kind, "turn": new, "heard": heard, "stop_ms": stop_ms, "detect_ms": (t_fire - onset) * 1000,
            "out_ms": (cut - t_fire) * 1000 if cut is not None else None, "fade_ok": fade_ok,
            "slow": stop_ms is not None and stop_ms > SLOW_MS, "clean": not reasons, "reasons": reasons}


async def reopen(rig: Rig) -> None:
    if not await rig.until(rig.gate.is_set, REPLY_TIMEOUT_S):
        raise RuntimeError(f"gate did not reopen within {REPLY_TIMEOUT_S} s; the previous reply may still be playing")


def fmt(v) -> str:
    return "-" if v is None else f"{v:.0f}"


def summarize(rows: list[dict], fake: bool) -> dict:
    tag = "sim" if fake else "measured"
    out = {"clean": sum(r["clean"] for r in rows), "n": len(rows), "failures": [(i, r["kind"], r["reasons"]) for i, r in enumerate(rows) if not r["clean"]]}
    print(f"\nclean {out['clean']}/{out['n']}")
    for key in ("stop_ms", "detect_ms", "out_ms"):
        vals = [r[key] for r in rows if r.get(key) is not None]
        med, p95 = pct(vals, (50, 95))
        out[key] = {"median": med, "p95": p95, "n": len(vals)}
        print(f"{key} ({tag}): median {med:.0f} p95 {p95:.0f} n={len(vals)}")
    stop = out["stop_ms"]
    out["stop_pass"] = bool(stop["n"]) and stop["median"] <= STOP_MEDIAN_MS and stop["p95"] <= SLOW_MS
    print(f"stop time verdict ({tag}): {'PASS' if out['stop_pass'] else 'FAIL'} "
          f"(median {stop['median']:.0f} <= {STOP_MEDIAN_MS} and p95 {stop['p95']:.0f} <= {SLOW_MS}); "
          f"{sum(r.get('slow', False) for r in rows)} trials slow (> {SLOW_MS} ms)")
    out["by_kind"] = {}
    for kind in POINTS:
        rs = [r for r in rows if r["kind"] == kind]
        stops = [r["stop_ms"] for r in rs if r.get("stop_ms") is not None]
        out["by_kind"][kind] = {"n": len(rs), "clean": sum(r["clean"] for r in rs), "stop_median": pct(stops, (50,))[0]}
        print(f"  {kind:<8} clean {out['by_kind'][kind]['clean']}/{len(rs)} stop median {out['by_kind'][kind]['stop_median']:.0f}")
    if not fake:
        print("note: device cues for boundary/last/drain are approximate; these rows do not establish edge coverage")
    fades = [r.get("fade_ok") for r in rows]
    out["fade"] = "n/a" if all(f is None for f in fades) else f"{sum(f is True for f in fades)}/{sum(f is not None for f in fades)}"
    print(f"fade tail below {FADE_ABS}: {out['fade']}")
    print(f"failures: {out['failures'] or 'none'}")
    return out


async def trials(rig: Rig, args, rng: random.Random, cue, result: dict) -> dict:
    kinds = [list(POINTS)[i % len(POINTS)] for i in range(args.trials)]
    rng.shuffle(kinds)
    rows = result.setdefault("trials", [])
    for i, kind in enumerate(kinds):
        await reopen(rig)
        rows.append(await run_trial(rig, kind, lambda r, k: cue(r, k, rng)))
        r = rows[-1]
        print(f"trial {i:02d} {kind:<8} heard {r.get('heard')} stop {fmt(r.get('stop_ms'))} detect {fmt(r.get('detect_ms'))} "
              f"out {fmt(r.get('out_ms'))} {'SLOW ' if r.get('slow') else ''}" + ("clean" if r["clean"] else f"FAIL {r['reasons']}"), flush=True)
    summary = summarize(rows, args.fake)
    if not args.fake:
        summary["input_overflows"] = rig.mic.overflows
        print(f"input overflows {rig.mic.overflows}")
    result["summary"] = summary
    return result


def alternates(msgs: list[dict]) -> bool:
    return all(a["role"] != b["role"] for a, b in zip(msgs, msgs[1:]))


async def false_trigger(rig: Rig, args, result: dict, cue=None) -> dict:
    mic = rig.mic
    rows = result.setdefault("rows", [])
    ended_all, false_replies, unsettled, was_reset = True, 0, False, False
    try:
        for i in range(args.replies):
            m, f0 = rig.mark(), len(mic.fires)
            if was_reset:
                rig.gate.set()
            await reopen(rig)
            await rig.start_reply(PROMPT)
            turn = mic.turn
            cue_task = asyncio.create_task(cue(rig, i)) if cue else None
            try:
                done = await rig.until(lambda: len(mic.fires) > f0
                                       or (turn in rig.reply_ends[m["reply_ends"]:] and rig.gate.is_set()), REPLY_TIMEOUT_S)
                fired = len(mic.fires) > f0
                settled = await rig.reset() if fired else True
            finally:
                if cue_task:
                    cue_task.cancel()
            ended = done and not fired
            ended_all &= ended
            calls = rig.calls[m["calls"]:]
            history_ok = not calls or (calls[0] == [{"role": "user", "content": PROMPT}]
                                       and all(alternates(c) for c in [*calls, rig.llm.messages]))
            rows.append({"reply": i + 1, "false_trigger": fired, "ended": ended, "interrupts": len(mic.fires) - f0,
                         "unsettled": not settled, "history_ok": history_ok, "fires": rig.fire_ctx[f0:]})
            print(f"reply {i + 1}/{args.replies}: interrupts {len(mic.fires) - f0}"
                  + (" (false trigger, chain reset)" if fired else "" if ended else " (no reply_end)"), flush=True)
            for c in rows[-1]["fires"]:
                since = c["since_first_audio_s"]
                print(f"  fire: mic rms before fire max {c['pre_max']:.4f} mean {c['pre_mean']:.4f}, "
                      f"{'-' if since is None else f'{since:.2f}'} s after first audio, playing {c['playing']} "
                      f"queue {c['queue_len']}, sentences heard {c['sentences_heard']}/{c['sentences_generated']}, "
                      f"onset to fire {c['onset_to_fire_ms']:.0f} ms", flush=True)
            false_replies += fired
            was_reset = fired
            if not settled:
                unsettled = True
                print(f"stopped early: chain still noisy after {RESET_TRIES} resets, not starting the next reply, "
                      f"{len(rows)}/{args.replies} replies run")
                break
            if false_replies >= MAX_FALSE_REPLIES:
                print(f"stopped early after {false_replies} false-trigger replies, {len(rows)}/{args.replies} replies run")
                break
    finally:
        result["fires"] = rig.fire_ctx
        floor = [r for is_floor, r in rig.levels if is_floor]
        # bins are TRACE_FRAMES consecutive floor frames; the gaps between replies are skipped, so not wall-clock 100 ms
        result["floor_trace_max_per_100ms"] = [round(max(floor[j:j + TRACE_FRAMES]), 4) for j in range(0, len(floor), TRACE_FRAMES)]
    peak = max(floor, default=0.0)
    margin = 20 * math.log10(SPEECH_RMS / peak) if peak else float("inf")
    interrupts = len(mic.fires)
    ok = interrupts == 0 and len(floor) > 0 and ended_all
    print(f"\nfalse triggers {interrupts} in {len(rows)}/{args.replies} replies; loudest mic rms during FLOOR {peak:.5f}, "
          f"margin vs SPEECH_RMS {margin:.1f} dB (info only); input overflows {mic.overflows}; "
          f"{len(floor)} FLOOR frames recorded, all replies reached reply_end: {ended_all}")
    print("PASS" if ok else "FAIL")
    result.update({"interrupts": interrupts, "replies": args.replies, "replies_run": len(rows), "false_trigger_replies": false_replies,
                   "stopped_early": unsettled or false_replies >= MAX_FALSE_REPLIES, "unsettled": unsettled, "floor_frames": len(floor), "all_replies_ended": ended_all,
                   "floor_peak_rms": peak, "margin_db": margin, "input_overflows": mic.overflows, "pass": ok})
    return result


ALT_THRESHOLDS = (0.015, 0.02, 0.025, 0.03, 0.04)


def longest_run(levels, threshold: float = SPEECH_RMS) -> int:
    voiced = gap = best = 0
    for level in levels:
        if level >= threshold:
            voiced, gap = voiced + 1, 0
        else:
            gap += 1
            if gap > HANG:
                voiced = 0
        best = max(best, voiced)
    return best


async def calibrate() -> dict:
    import sounddevice as sd

    gate = asyncio.Event()
    gate.set()
    device = select_audio_device()
    mic = MicSource(gate, device=device)
    mic.broadcast = lambda frame: None
    levels: list[float] = []

    async def collect():
        while True:
            block, _ = await mic.frames.get()
            levels.append(rms(block))

    mic.listen = collect
    task = asyncio.create_task(mic.run())
    await until(lambda: mic.latency > 0, 10, task)
    print(f"mic stream latency {mic.latency * 1000:.0f} ms")
    t = np.arange(WINDOW_S * TTS_SR) / TTS_SR
    tone = (TONE_AMP * np.sin(2 * np.pi * 440 * t)).astype(np.float32)  # (T,) float64 -> (T,) float32
    prompts = {"silence": "stay silent", "speech": "speak normally",
               "leakage": "stay silent while a 440 Hz tone plays through the headphones"}
    stats = {}
    for name, prompt in prompts.items():
        print(f"\n{name}: {prompt} for {WINDOW_S} s, starting in 3 s", flush=True)
        if name == "leakage":
            print(f"WARNING: a tone at {TONE_AMP} full scale will play through the output; keep the headphones at a low volume", flush=True)
        await asyncio.sleep(3)
        start = len(levels)
        if name == "leakage":
            sd.play(tone, TTS_SR, device=device)
        print("GO", flush=True)
        await asyncio.sleep(WINDOW_S)
        if name == "leakage":
            sd.stop()
        w = np.array(levels[start:])
        med, p90, p95, peak = (float(x) for x in (*np.percentile(w, [50, 90, 95]), w.max()))
        stats[name] = {"median": med, "p90": p90, "p95": p95, "max": peak, "n_frames": len(w),
                       "frac_above_speech_rms": float(np.mean(w >= SPEECH_RMS)),
                       "margin_db": 20 * math.log10(SPEECH_RMS / peak) if peak else float("inf")}
        s = stats[name]
        print(f"{name}: rms median {med:.5f} p90 {p90:.5f} p95 {p95:.5f} max {peak:.5f}, "
              f"{100 * s['frac_above_speech_rms']:.0f}% of frames >= SPEECH_RMS {SPEECH_RMS}")
        per_s = MIC_SR // FRAME
        profile = [float(w[i:i + per_s].max()) for i in range(0, len(w), per_s)]
        s["longest_run"] = longest_run(w)
        s["would_fire"] = s["longest_run"] >= MIN_FRAMES
        s["max_rms_per_s"] = profile
        s["would_fire_at"] = {str(th): longest_run(w, th) >= MIN_FRAMES for th in ALT_THRESHOLDS}
        print(f"{name}: longest_run {s['longest_run']} frames (need {MIN_FRAMES}), would_fire: {'yes' if s['would_fire'] else 'no'}")
        print(f"{name}: max rms per second: " + " ".join(f"{x:.4f}" for x in profile))
        print(f"{name}: " + " ".join(f"would_fire@{th}: {'yes' if v else 'no'}" for th, v in s["would_fire_at"].items()))
    for name in ("silence", "leakage"):
        print(f"{name} margin vs SPEECH_RMS: {stats[name]['margin_db']:.1f} dB (need >= {MARGIN_DB})")
    print(f"speech p90 vs SPEECH_RMS: {20 * math.log10(stats['speech']['p90'] / SPEECH_RMS):+.1f} dB")
    print(f"mic stream latency {mic.latency * 1000:.0f} ms, input overflows {mic.overflows}")
    task.cancel()
    return {"stats": stats, "mic_latency_ms": mic.latency * 1000, "input_overflows": mic.overflows}


async def drive(rig: Rig, body):
    rig.task = asyncio.create_task(rig.pipe.run())
    try:
        if not rig.fake:
            await rig.until(lambda: rig.spk.stream is not None and rig.mic.latency > 0, 10)
            print(rig.startup_line(), flush=True)
        return await body
    finally:
        rig.task.cancel()


async def run_fake(args, rng: random.Random, result: dict, cue=None) -> dict:
    knobs = {"think": THINK_S, "gap": 0.1 if args.false_trigger else GAP_S}
    rig = Rig(fake_fns(knobs), None, True, knobs=knobs)

    async def body():
        await feed(rig, [QUIET] * PREROLL)
        if args.false_trigger:
            return await false_trigger(rig, args, result, cue or fake_burst)
        return await trials(rig, args, rng, fake_cue, result)

    return await drive(rig, body())


async def run_device(args, rng: random.Random, fns: dict, profile, device, result: dict) -> dict:
    rig = Rig(fns, profile, False, device=device)
    return await drive(rig, false_trigger(rig, args, result) if args.false_trigger else trials(rig, args, rng, device_cue, result))


def main() -> None:
    parser = argparse.ArgumentParser(description="L2 barge-in: fake chain, device calibration, false-trigger check, interruption trials")
    parser.add_argument("--fake", action="store_true", help="sim speaker and stand-in models, mic driven by fed frames (needs --trials or --false-trigger)")
    parser.add_argument("--trials", type=int)
    parser.add_argument("--calibrate", action="store_true")
    parser.add_argument("--false-trigger", action="store_true")
    parser.add_argument("--replies", type=int, default=30)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--voice", default="pritam", help="profile name under resona_base/profiles/")
    parser.add_argument("--out", type=Path, help="json path; relative paths are under eval/results/")
    args = parser.parse_args()
    if sum([args.calibrate, args.false_trigger, args.trials is not None]) != 1:
        parser.error("choose exactly one of --calibrate, --false-trigger, --trials N")
    if args.fake and args.calibrate:
        parser.error("--fake works with --trials or --false-trigger only")

    rng = random.Random(args.seed)
    result: dict = {}
    try:
        if args.calibrate:
            result.update(asyncio.run(calibrate()))
        elif args.fake:
            asyncio.run(run_fake(args, rng, result))
        else:
            refuse_if_busy()
            device = select_audio_device()
            from resona_base import VoiceProfile

            fns, profile = real_fns(), VoiceProfile.load(PROFILES_DIR / f"{args.voice}.pt")
            warmup(fns, profile)
            asyncio.run(run_device(args, rng, fns, profile, device, result))
    finally:
        if args.out and result:
            out = RESULTS_DIR / args.out
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps({"args": {k: str(v) for k, v in vars(args).items()}, **result}, indent=2))
            print(f"wrote {out}")


if __name__ == "__main__":
    code = 0
    try:
        main()
    except SystemExit as e:
        code = e.code if isinstance(e.code, int) else 1
        if isinstance(e.code, str):
            print(e.code, file=sys.stderr)
    except BaseException:
        traceback.print_exc()
        code = 1
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)
