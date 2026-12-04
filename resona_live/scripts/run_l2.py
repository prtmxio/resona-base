import argparse
import asyncio
import json
import math
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import tomllib
import traceback
from pathlib import Path

import numpy as np
from run_l1 import DEFAULT_CLIPS, PROFILES_DIR, REPLY_TIMEOUT_S, fake_clips, load_clips, make_pools, pct, real_fns, tap, warmup
from run_leak import mic_signal, output_blocks, real_reply, synthetic_reply, user_clip

from resona_live.app import DEFAULT_COMPANIONS
from resona_live.processors.llm import CUT_OFF

from resona_live.aec import AecError, AecSession
from resona_live.audio import select_audio_device
from resona_live.frames import MIC_SR, TTS_SR, Control, Interrupt, Transcript, TTSAudio, TurnEnd
from resona_live.pipeline import Pipeline
from resona_live.processors.asr import ASR
from resona_live.processors.llm import LLM
from resona_live.processors.mic import ECHO_WINDOW_S, FRAME, HANG, MIN_FRAMES, PREROLL, SPEECH_RMS, MicSource
from resona_live.processors.speaker import OutputLevel, SimSpeaker, Speaker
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
NEW_CALL_TIMEOUT_S = 20
FIRST_AUDIO_TIMEOUT_S = 60
FIRST_CALL_TIMEOUT_S = 15
WORKERS_IDLE_TIMEOUT_S = 15
AUTO_DEADLINE_S = 25 * 60
TRIAL_TIMEOUT_S = 120
LATE_MAX = 0.25
PAUSE_FRAMES = 12
FRAME_MS = FRAME * 1000 // MIC_SR
INPUT_LATENCY_MS = 25
PROMPT = "Tell me a short story about a lighthouse keeper in about four sentences."

REPLY = [f"Sentence {i} here, then {i} more, and {i} end." for i in range(1, 5)]
PIECE_S = 0.04
THINK_S = 0.06
GAP_S = 0.02
LOUD = 0.3 * np.ones(FRAME, dtype=np.float32)
QUIET = np.zeros(FRAME, dtype=np.float32)

# auto mode: seconds after first audio (early, mid) or after reply start (think); drain is remaining queued audio;
# the injected segment runs at least `segment` s and ends at the first 0.3 s pause up to `max` s, then `tail` s of silence
AUTO_TIMING = {"think": 0.2, "early": (0, 0.4), "mid": (1.0, 2.5), "drain": 0.45, "segment": 1.2, "max": 3.0, "tail": 2.0}
FAKE_AUTO_TIMING = {"think": 0.1, "early": (0, 0.1), "mid": (0.2, 0.5), "drain": 0.45, "segment": 0.6, "max": 0.6, "tail": 0.6, "piece": 0.1}

# sim only: fire window in seconds after first audio; think fires while the LLM is still thinking
POINTS = {"think": None, "early": (0.01, 0.05), "mid": (0.15, 0.21), "boundary": (0.237, 0.243),
          "last": (0.39, 0.43), "drain": (0.44, 0.46)}


def heard_text(sentences: list[str], n: int) -> str:
    if n == 0:
        return CUT_OFF.strip()
    text = " ".join(sentences[:n])
    return text if n >= len(sentences) else text + CUT_OFF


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
    def __init__(self, fns: dict, profile, fake: bool, device=None, knobs: dict | None = None, auto: bool = False):
        self.fake, self.knobs, self.auto = fake, knobs, auto
        self.gate = asyncio.Event()
        self.gate.set()
        pools = make_pools("separate")
        self.spk = SimSpeaker(self.gate) if fake else Speaker(self.gate, device=device)
        self.mic = MicSource(self.gate, device=device, level=self.spk.level)
        self.turn = Turn(pools["turn"], fns["turn"], gate=self.gate)
        self.asr = ASR(pools["asr"], fns["asr"])
        self.llm = LLM(pools["llm"], fns["llm"], **({"target_chars": 10, "min_words": 2} if fake else {}))
        self.tts = TTS(pools["tts"], profile, "en-us", fn=fns["tts"])
        self.pipe = Pipeline(self.mic, self.turn, self.asr, self.llm, self.tts, self.spk)
        self.events, self.audio_in, self.reply_ends = [], [], []
        self.turn_ends, self.transcripts, self.calls, self.replies = [], [], [], []
        self.levels: list[tuple[bool, float]] = []
        self.fire_ctx: list[dict] = []
        self.snaps: list[tuple[float, str, list[dict]]] = []
        self.llm_inflight = 0
        self.cut_block = None
        self.task = None
        self.mic.broadcast = self.spk.report = self.broadcast
        if fake or auto:
            self.mic.run = self.mic.listen
        self._tap()

    def broadcast(self, frame) -> None:
        self.events.append((time.perf_counter(), frame))
        self.pipe.broadcast(frame)
        if isinstance(frame, Interrupt) or (isinstance(frame, Control) and frame.name == "heard"):
            self.snaps.append((time.perf_counter(), "interrupt" if isinstance(frame, Interrupt) else "heard", [dict(x) for x in self.llm.messages]))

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
                self.llm_inflight += 1
                inner = fn(messages)
                try:
                    for s in inner:
                        sentences.append(s)
                        yield s
                finally:
                    try:
                        inner.close()
                    finally:
                        self.llm_inflight -= 1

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
        return {k: len(getattr(self, k)) for k in ("events", "audio_in", "reply_ends", "turn_ends", "transcripts", "calls", "snaps")}

    def until(self, pred, timeout: float):
        return until(pred, timeout, self.task)

    async def start_reply(self, prompt: str) -> None:
        self.llm.messages = []
        self.mic.turn += 1
        self.gate.clear()
        await self.llm.inbox.put(Transcript(self.mic.turn, prompt))

    async def workers_idle(self, timeout: float) -> bool:
        deadline = time.perf_counter() + timeout
        if not await self.until(lambda: self.llm_inflight == 0, timeout):
            return False
        # a no-op queued on the single-worker TTS pool returns only after every render submitted before it
        try:
            await asyncio.wait_for(asyncio.get_running_loop().run_in_executor(self.tts.pool, lambda: None), max(0.0, deadline - time.perf_counter()))
        except TimeoutError:
            return False
        return True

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
        mic = "" if self.auto else f"mic stream latency {self.mic.latency * 1000:.0f} ms, "
        return f"{mic}output stream latency {self.spk.stream.latency * 1000:.0f} ms"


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


async def run_trial(rig: Rig, kind: str, cue, judge=None) -> dict:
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
        return await (judge or judge_trial)(rig, kind, m, f0, cue_task, cuts)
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
        want = heard_text(rig.replies[m["calls"]], heard or 0)
        last = calls[1]
        tail_ok = last[-2] == {"role": "assistant", "content": want} if heard is not None else len(last) == 1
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


def remaining_s(spk) -> float:
    if isinstance(spk, SimSpeaker):
        return 0.0 if spk._play_end is None else max(0.0, spk._play_end - spk.clock())
    with spk.lock:
        return sum(len(data) - pos for data, pos in spk.queue if data is not None) / TTS_SR


def heard_now(spk) -> int:
    if isinstance(spk, SimSpeaker):
        now = spk.clock()
        return max((v[1] for t, v in spk._markers if t <= now), default=0)
    return spk._heard


def injection_ready(kind: str, queued: bool, remaining: float, drain_s: float) -> bool:
    return queued and (kind == "last" or remaining <= drain_s)


def speech_frames(clip: np.ndarray, segment_s: float, tail_s: float, max_s: float | None = None) -> list[np.ndarray]:
    n = len(clip) // FRAME
    frames = clip[: n * FRAME].reshape(n, FRAME)  # (T,) -> (n, FRAME)
    levels = [rms(f) for f in frames]
    start = next((i for i in range(n) if levels[i] >= SPEECH_RMS and longest_run(levels[i : i + 2 * MIN_FRAMES]) >= MIN_FRAMES), None)
    if start is None:
        raise ValueError("clip has no speech run long enough to fire the detector")
    lo, hi = start + round(segment_s * MIC_SR / FRAME), start + round((max_s or segment_s) * MIC_SR / FRAME)
    end = next((i for i in range(lo, min(hi, n) + 1) if i + PAUSE_FRAMES <= n and all(l < SPEECH_RMS for l in levels[i : i + PAUSE_FRAMES])), lo)
    return list(frames[start:end]) + [QUIET] * round(tail_s * MIC_SR / FRAME)


def usable_clips(names: list[str], clips: list[np.ndarray], timing: dict) -> list[tuple[str, list]]:
    out = []
    for name, clip in zip(names, clips):
        try:
            out.append((name, speech_frames(clip, timing["segment"], timing["tail"], timing["max"])))
        except ValueError:
            print(f"skipping clip {name}: no speech run long enough to fire the detector")
    if not out:
        raise ValueError("no usable clip")
    return out


async def auto_cue(rig: Rig, kind: str, rng: random.Random, name: str, frames: list, timing: dict, calls0: int) -> dict:
    spk, turn = rig.spk, rig.mic.turn

    def queued() -> bool:
        return turn in rig.reply_ends

    def wait(pred, timeout=60):
        return rig.until(lambda: pred() or (queued() and remaining_s(spk) <= 0), timeout)

    if kind == "think":
        if not await rig.until(lambda: len(rig.calls) > calls0, FIRST_CALL_TIMEOUT_S):
            return {"clip": name, "abort": f"no generate call for the reply within {FIRST_CALL_TIMEOUT_S} s"}
        await asyncio.sleep(timing["think"])
    else:
        if not await rig.until(lambda: spk.first_audio is not None, FIRST_AUDIO_TIMEOUT_S):
            return {"clip": name, "abort": f"no first audio within {FIRST_AUDIO_TIMEOUT_S} s"}
        if kind in ("early", "mid"):
            lo, hi = timing[kind]
            await asyncio.sleep(max(0.0, spk.first_audio + rng.uniform(lo, hi) - time.perf_counter()))
        elif kind == "boundary":
            heard = heard_now(spk)
            await wait(lambda: heard_now(spk) > heard)
        else:
            await wait(lambda: injection_ready(kind, queued(), remaining_s(spk), timing["drain"]))
    info = {"clip": name, "remaining_s": remaining_s(spk)}
    await feed(rig, frames)
    return info


def is_late(was_interrupt: bool, cut: float | None, finished: bool) -> bool:
    return finished and (not was_interrupt or cut is None)


async def judge_auto(rig: Rig, kind: str, m: dict, f0: int, cue_task, cuts: list) -> dict:
    mic = rig.mic
    info = await cue_task
    row = {"kind": kind, "clip": info["clip"], "remaining_s": info.get("remaining_s"), "late": False, "slow": False,
           "relisten": None, "relisten_reasons": []}
    if info.get("abort"):
        return {**row, "clean": False, "reasons": [info["abort"]]}
    if not await rig.until(lambda: len(mic.fires) > f0, FIRE_TIMEOUT_S):
        return {**row, "clean": False, "reasons": ["no speech detected"]}
    new = mic.turn
    onset, t_fire, was_interrupt = mic.fires[f0]
    ctx = rig.fire_ctx[f0]
    acked = any(t < t_fire and isinstance(f, Control) and f.name == "heard" for t, f in rig.events[m["events"]:])
    finished = acked and not ctx.get("playing", True) and not ctx.get("queue_len", 1)

    def heard_n():
        return next((f.value[1] for t, f in rig.events[m["events"]:] if t >= t_fire and isinstance(f, Control) and f.name == "heard"), None)

    await rig.until(lambda: heard_n() is not None, 0.3)
    heard = heard_n()
    if heard is not None:
        await rig.until(lambda: cuts, 1.0)
    cut = cuts[0] if cuts else None
    row.update(turn=new, heard=heard, detect_ms=(t_fire - onset) * 1000)
    if is_late(was_interrupt, cut, finished):
        return {**row, "stop_ms": None, "out_ms": None, "fade_ok": None, "late": True, "clean": True, "reasons": []}
    reasons = []
    if not was_interrupt:
        reasons.append("fire was not an interrupt (gate was open)")
    if cut is None and kind != "think":
        reasons.append("no cut recorded")
    stale = [t for t, turn in rig.audio_in[m["audio_in"]:] if t > t_fire and turn < new]
    if stale:
        reasons.append(f"{len(stale)} old-turn TTSAudio enqueued after fire")
    fade_ok = None if rig.fake else fade_is_clean(rig.cut_block)
    if fade_ok is False:
        reasons.append("fade tail not below 0.01")
    snaps = rig.snaps[m["snaps"]:]
    # the heard report lands after t_fire; the Interrupt is broadcast just before t_fire is stamped, so anchor it to the onset
    since, want_kind = (t_fire, "heard") if heard is not None else (onset, "interrupt")
    after = [msgs for t, k, msgs in snaps if k == want_kind and t >= since][:1]
    if after:
        user = {"role": "user", "content": PROMPT}
        want = [user, {"role": "assistant", "content": heard_text(rig.replies[m["calls"]], heard)}] if heard is not None else [user]
        if after[0] != want:
            reasons.append(f"history after cut roles {[x['role'] for x in after[0]]} expected {[x['role'] for x in want]}, "
                           f"content equal {[a == b for a, b in zip(after[0], want)]}")
        if not alternates(after[0]):
            reasons.append("history after cut: roles do not alternate")
    stop_ms = (cut - onset) * 1000 if cut is not None else None
    relisten = []
    if not await rig.until(lambda: len(rig.calls) - m["calls"] >= 2, NEW_CALL_TIMEOUT_S):
        relisten.append(f"no new generate call within {NEW_CALL_TIMEOUT_S} s of the cut")
    if new not in rig.turn_ends[m["turn_ends"]:]:
        relisten.append(f"no TurnEnd for the new turn within {NEW_CALL_TIMEOUT_S} s")
    texts = [t for turn, t in rig.transcripts[m["transcripts"]:] if turn == new]
    if not texts:
        relisten.append("no transcript for the new turn")
    elif len(rig.calls) - m["calls"] >= 2:
        last = rig.calls[m["calls"] + 1]
        user = {"role": "user", "content": PROMPT}
        if heard is not None:
            want = [user, {"role": "assistant", "content": heard_text(rig.replies[m["calls"]], heard)}, {"role": "user", "content": texts[0]}]
        else:
            want = [{"role": "user", "content": f"{PROMPT} {texts[0]}"}]
        if last != want:
            relisten.append(f"history seen by the new call roles {[x['role'] for x in last]} expected {[x['role'] for x in want]}, "
                            f"content equal {[a == b for a, b in zip(last, want)]}")
        if not alternates(last):
            relisten.append("history seen by the new call: roles do not alternate")
    if not rig.fake:
        print(f"  asr: {texts!r}")
    return {**row, "stop_ms": stop_ms, "out_ms": (cut - t_fire) * 1000 if cut is not None else None, "fade_ok": fade_ok,
            "slow": stop_ms is not None and stop_ms > SLOW_MS, "clean": not reasons, "reasons": reasons,
            "relisten": not relisten, "relisten_reasons": relisten}


def fmt(v) -> str:
    return "-" if v is None else f"{v:.0f}"


def summarize(rows: list[dict], fake: bool, auto: bool = False) -> dict:
    tag = "sim" if fake else "measured"
    failures = [(i, r["kind"], r["reasons"]) for i, r in enumerate(rows) if not r["clean"]]
    all_rows, rows = rows, [r for r in rows if not r.get("late")]
    out = {"clean": sum(r["clean"] for r in rows), "n": len(rows), "late": len(all_rows) - len(rows), "failures": failures}
    print(f"\nclean {out['clean']}/{out['n']}")
    if auto:
        rl = [r for r in rows if r.get("relisten") is not None]
        out["relisten"] = {"ok": sum(r["relisten"] for r in rl), "n": len(rl),
                           "failures": [(i, r["kind"], r["relisten_reasons"]) for i, r in enumerate(all_rows) if r.get("relisten") is False]}
        print(f"relisten {out['relisten']['ok']}/{out['relisten']['n']} (TurnEnd, ASR, new generate call, merged history; does not affect clean)")
        print(f"late {out['late']}: drain/last trials where the reply had objectively finished before the fire (no cut possible); "
              f"excluded from clean and the stats below")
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
        late = sum(r.get("late", False) for r in all_rows if r["kind"] == kind)
        out["by_kind"][kind] = {"n": len(rs), "clean": sum(r["clean"] for r in rs), "late": late, "stop_median": pct(stops, (50,))[0]}
        print(f"  {kind:<8} clean {out['by_kind'][kind]['clean']}/{len(rs)} late {late} stop median {out['by_kind'][kind]['stop_median']:.0f}")
    if not fake and not auto:
        print("note: device cues for boundary/last/drain are approximate; these rows do not establish edge coverage")
    fades = [r.get("fade_ok") for r in rows]
    out["fade_fail"] = sum(f is False for f in fades)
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


async def auto_trials(rig: Rig, args, rng: random.Random, clips: list, timing: dict, result: dict) -> dict:
    kinds = [list(POINTS)[i % len(POINTS)] for i in range(args.auto_trials)]
    rng.shuffle(kinds)
    rows = result.setdefault("trials", [])
    t_end = time.perf_counter() + AUTO_DEADLINE_S
    await feed(rig, [QUIET] * PREROLL)
    for i, kind in enumerate(kinds):
        if time.perf_counter() > t_end:
            raise TimeoutError
        rig.gate.set()
        name, frames = clips[i % len(clips)]
        failed = {"kind": kind, "clip": name, "late": False, "slow": False, "relisten": None, "relisten_reasons": [], "clean": False}
        if not await rig.workers_idle(WORKERS_IDLE_TIMEOUT_S):
            row = {**failed, "reasons": [f"previous reply still running after {WORKERS_IDLE_TIMEOUT_S} s"]}
        else:
            calls0 = len(rig.calls)
            try:
                row = await asyncio.wait_for(run_trial(rig, kind, lambda r, k: auto_cue(r, k, rng, name, frames, timing, calls0), judge_auto), TRIAL_TIMEOUT_S)
            except TimeoutError:
                row = {**failed, "reasons": [f"trial exceeded {TRIAL_TIMEOUT_S} s"]}
            except Exception as e:
                if rig.task.done():
                    raise
                row = {**failed, "reasons": [f"unexpected error: {type(e).__name__}"]}
        rows.append(row)
        status = "LATE" if row["late"] else "clean" if row["clean"] else f"FAIL {row['reasons']}"
        relisten = "" if row["relisten"] is None else " relisten ok" if row["relisten"] else f" relisten FAIL {row['relisten_reasons']}"
        print(f"trial {i:02d} {kind:<8} heard {row.get('heard')} stop {fmt(row.get('stop_ms'))} detect {fmt(row.get('detect_ms'))} "
              f"out {fmt(row.get('out_ms'))} {status}{relisten} clip {name}", flush=True)
        if not await rig.reset():
            result["unsettled"] = True
            print(f"stopped early: chain did not settle after {RESET_TRIES} resets, {len(rows)}/{args.auto_trials} trials run")
            break
        rig.gate.set()
    return result


async def auto_run(rig: Rig, args, rng: random.Random, clips: list, timing: dict, result: dict) -> dict:
    try:
        await asyncio.wait_for(auto_trials(rig, args, rng, clips, timing, result), AUTO_DEADLINE_S)
    except TimeoutError:
        result["deadline"] = True
        print(f"stopped: deadline of {AUTO_DEADLINE_S} s reached, {len(result.get('trials', []))}/{args.auto_trials} trials run")
    rows = result.setdefault("trials", [])
    summary = summarize(rows, rig.fake, auto=True)
    stops = [r["stop_ms"] for r in rows if not r["late"] and r.get("stop_ms") is not None]
    med, p95 = pct(stops, (50, 95))
    extra = FRAME_MS + INPUT_LATENCY_MS
    live_pass = bool(stops) and med + extra <= STOP_MEDIAN_MS and p95 + extra <= SLOW_MS
    summary["live_mic_estimate"] = {"frame_ms": FRAME_MS, "input_latency_ms": INPUT_LATENCY_MS, "stop_median": med + extra,
                                    "stop_p95": p95 + extra, "stop_pass": live_pass}
    unsettled, deadline = result.get("unsettled", False), result.get("deadline", False)
    late_frac = summary["late"] / max(len(rows), 1)
    problems = [p for ok, p in ((not deadline, "deadline hit, run incomplete"), (not unsettled, "chain unsettled, run incomplete"),
                                (len(rows) == args.auto_trials, "fewer trials than requested"),
                                (summary["n"] > 0 and summary["clean"] == summary["n"], "yield failures"),
                                (summary["stop_pass"], f"measured stop time over target (median {med:.0f}, p95 {p95:.0f})"),
                                (live_pass, f"live-mic lower-bound estimate over target (median {med + extra:.0f}, p95 {p95 + extra:.0f})"),
                                (late_frac <= LATE_MAX, f"late {late_frac:.0%} of trials exceeds {LATE_MAX:.0%}")) if not ok]
    summary.update({"unsettled": unsettled, "deadline": deadline, "late_fraction": late_frac, "pass": not problems, "problems": problems})
    if late_frac > LATE_MAX:
        print(f"WARNING: {summary['late']}/{len(rows)} trials were late (> {LATE_MAX:.0%}): the drain/last cut paths were barely exercised, "
              "this run does not establish yield at the end of a reply")
    print(f"stop_ms is measured from feed time of the first speech frame: it EXCLUDES mic ADC latency. LOWER-BOUND estimate for a live mic "
          f"(+{FRAME_MS} ms block delivery +{INPUT_LATENCY_MS} ms input latency, measured earlier, not re-measured): median {med + extra:.0f} "
          f"p95 {p95 + extra:.0f} -> {'PASS' if live_pass else 'FAIL'}")
    print(f"plan target: stop median <= {STOP_MEDIAN_MS} ms, p95 <= {SLOW_MS} ms; fade tail failures {summary['fade_fail']}")
    print("NOT covered: the live mic ADC path, speaker-to-mic echo/leakage, human speech variability (one speaker, a few recorded clips), "
          "event-loop stalls (onset is the actual feed time, so a stalled feed is partly hidden)")
    print(f"auto verdict: {'PASS' if not problems else 'FAIL: ' + '; '.join(problems)}")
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


class CalibrationError(Exception):
    pass


NOISE_S = 1.5
SETTLE_S_ECHO = 0.3
LEAK_MIN_DB = 6
K_MARGIN = 1.5
K_MAX = 100.0
HEADROOM_WARN_DB = 6
MIN_ECHO_FRAMES = 20
MAX_REPLY_S = 10
MIN_REPLY_S = 3
DELAY_ASSUMED_MS = (20, 80)
LIVE_TIMEOUT_S = 10
ECHO_JSON = "echo_calibration.json"


def recommend_k(rho_p999: float) -> float:
    k = K_MARGIN * rho_p999
    if not math.isfinite(k) or k <= 0:
        raise CalibrationError(f"cannot recommend echo_k from rho p99.9 = {rho_p999}")
    return min(k, K_MAX)


def estimate_delay(mic_x: np.ndarray, mic_adc: np.ndarray, out_env: np.ndarray, out_t0: float) -> tuple[float, float]:
    hop = FRAME / MIC_SR
    out_t = out_t0 + (np.arange(len(out_env)) + 0.5) * hop
    mid = mic_adc + hop / 2
    best, best_corr = 0.0, -2.0
    for lag in np.arange(0.0, 0.3001, 0.005):
        shifted = np.interp(mid - lag, out_t, out_env, left=0.0, right=0.0)
        if shifted.std() == 0 or mic_x.std() == 0:
            continue
        corr = float(np.corrcoef(mic_x, shifted)[0, 1])
        if corr > best_corr:
            best, best_corr = lag, corr
    return best * 1000, best_corr


def envelope(reply: np.ndarray) -> np.ndarray:
    n = len(reply) * MIC_SR // TTS_SR // FRAME
    hop = FRAME * TTS_SR // MIC_SR
    return np.array([rms(reply[i * hop : (i + 1) * hop]) for i in range(n)])  # (N,) at 24 kHz -> (n,) per 25 ms


def headroom_lines(headroom_db: float) -> list[str]:
    if headroom_db < 0:
        return [f"barge-in impossible at this volume: lower volume by >= {-headroom_db + 3:.0f} dB or use --half-duplex"]
    if headroom_db < HEADROOM_WARN_DB:
        return [f"warning: only {headroom_db:.1f} dB of headroom, barge-in will be marginal at this volume"]
    return [f"headroom {headroom_db:.1f} dB, barge-in should work at this volume"]


def speech_rms(clips: list[np.ndarray]) -> float:
    levels = [rms(c[i : i + FRAME]) for c in clips for i in range(0, len(c) - FRAME + 1, FRAME)]
    return float(np.median([x for x in levels if x >= SPEECH_RMS]))


def analyze(rec: dict, user_rms: float) -> dict:
    noise = max(float(np.percentile(rec["noise_x"], 90)), 1e-9)
    # below SPEECH_RMS the detector's floor already dominates k * ref, and noise over a near-zero ref would inflate rho
    mask = (rec["play_ref"] >= SPEECH_RMS) & rec["play_speaking"]
    if mask.sum() < MIN_ECHO_FRAMES:
        raise CalibrationError(f"only {int(mask.sum())} playback frames recorded")
    x, ref = rec["play_x"][mask], rec["play_ref"][mask]
    leak_db = 20 * math.log10(float(np.median(x)) / noise)
    if leak_db < LEAK_MIN_DB:
        raise CalibrationError("no leak measured (headphones not leaking or wrong input device)")
    rho = x / ref
    p50, p999 = (float(v) for v in np.percentile(rho, [50, 99.9]))
    k = recommend_k(p999)
    ref_p50 = float(np.median(ref))
    near = (rec["play_adc"] >= rec["first_audio"] - 0.05) & (rec["play_adc"] <= rec["first_audio"] + len(rec["out_env"]) * FRAME / MIC_SR + 0.4)
    delay_ms, corr = estimate_delay(rec["play_x"][near], rec["play_adc"][near], rec["out_env"], rec["first_audio"])
    headroom = 20 * math.log10(user_rms / (k * ref_p50))
    warnings = []
    if corr < 0.3:
        warnings.append(f"delay estimate unreliable (correlation {corr:.2f})")
    elif not DELAY_ASSUMED_MS[0] <= delay_ms <= DELAY_ASSUMED_MS[1]:
        warnings.append(f"output->mic delay {delay_ms:.0f} ms is outside the assumed {DELAY_ASSUMED_MS[0]}-{DELAY_ASSUMED_MS[1]} ms")
    if delay_ms > ECHO_WINDOW_S * 1000:
        warnings.append(f"delay exceeds ref_window_ms ({ECHO_WINDOW_S * 1000:.0f}); raise ref_window_ms")
    return {"echo_k": k, "rho_p50": p50, "rho_p999": p999, "ref_p50": ref_p50, "noise_floor_rms": noise,
            "playback_rms_median": float(np.median(x)), "leak_db": leak_db, "delay_ms": delay_ms, "delay_corr": corr,
            "user_speech_rms": user_rms, "headroom_dB": headroom, "n_echo_frames": int(mask.sum()), "warnings": warnings}


def set_echo_k(path: Path, k: float) -> str:
    text = f"{k:.4g}"
    if not math.isfinite(k) or float(text) <= 0:
        raise CalibrationError(f"refusing to write echo_k = {k}")
    lines = path.read_text().splitlines()
    header = next((i for i, line in enumerate(lines) if re.fullmatch(r"\s*\[audio\]\s*(#.*)?", line)), None)
    new = f"echo_k = {text}"
    if header is None:
        lines += ["", "[audio]", new]
    else:
        end = next((i for i in range(header + 1, len(lines)) if lines[i].lstrip().startswith("[")), len(lines))
        key = next((i for i in range(header + 1, end) if re.match(r"\s*echo_k\s*=", lines[i])), None)
        if key is None:
            lines.insert(header + 1, new)
        else:
            comment = re.search(r"\s+#.*$", lines[key])
            lines[key] = new + (comment.group(0) if comment else "")
    out = "\n".join(lines) + "\n"
    tomllib.loads(out)
    tmp = tempfile.NamedTemporaryFile("w", dir=path.parent, prefix=path.name, suffix=".tmp", delete=False)
    with tmp:
        tmp.write(out)
    shutil.copymode(path, tmp.name)
    os.replace(tmp.name, path)
    return new


def split_frames(frames: list[tuple[float, float, float, bool]], t_live: float, t_play: float) -> dict:
    noise = [f for f in frames if t_live + SETTLE_S_ECHO <= f[1] < t_play - 0.05]
    play = [f for f in frames if f[1] >= t_play]
    if not noise or not play:
        raise CalibrationError("no frames recorded")
    return {"noise_x": np.array([f[0] for f in noise]), "play_x": np.array([f[0] for f in play]),
            "play_adc": np.array([f[1] for f in play]), "play_ref": np.array([f[2] for f in play]),
            "play_speaking": np.array([f[3] for f in play])}


def record_fake(reply: np.ndarray, g: float = 0.3, d_ms: int = 50, sigma: float = 0.003) -> dict:
    from scipy.signal import resample_poly

    reply16 = resample_poly(reply, 2, 3).astype(np.float32)  # (N,) at 24 kHz -> (2N/3,) at 16 kHz
    t_play = NOISE_S + SETTLE_S_ECHO
    lead = np.zeros(int(t_play * MIC_SR), dtype=np.float32)
    mic = np.concatenate([lead, mic_signal(reply16, g, d_ms, 0.0, seed=1)]) + np.random.default_rng(2).normal(0, sigma, len(lead) + len(reply16) + MIC_SR).astype(np.float32)
    blocks = [(a + t_play, b + t_play, r) for a, b, r in output_blocks(reply)]
    level, bi, frames = OutputLevel(), 0, []
    for k in range(len(mic) // FRAME):
        adc = k * FRAME / MIC_SR
        while bi < len(blocks) and blocks[bi][0] <= adc:
            level.add(*blocks[bi])
            bi += 1
        frames.append((rms(mic[k * FRAME : (k + 1) * FRAME]), adc, level.ref(adc - ECHO_WINDOW_S, adc + FRAME / MIC_SR), level.speaking(adc)))
    return {**split_frames(frames, 0.0, t_play), "first_audio": t_play, "out_env": envelope(reply)}


async def record_real(reply: np.ndarray, device) -> dict:
    gate = asyncio.Event()
    gate.set()
    spk = Speaker(gate, device=device)
    mic = MicSource(gate, device=device, level=spk.level)
    mic.broadcast = lambda frame: None
    frames: list[tuple[float, float, float, bool]] = []

    async def collect():
        while True:
            block, adc = await mic.frames.get()
            frames.append((rms(block), adc, spk.level.ref(adc - ECHO_WINDOW_S, adc + FRAME / MIC_SR), spk.level.speaking(adc)))

    mic.listen = collect
    tasks = [asyncio.create_task(mic.run()), asyncio.create_task(spk.run())]

    async def wait(pred, timeout: float, what: str) -> None:
        if not await until(lambda: pred() or any(t.done() for t in tasks), timeout):
            raise CalibrationError(f"{what} timed out after {timeout:.0f} s")
        for t in tasks:
            if t.done():
                t.result()
                raise CalibrationError("an audio stream task ended early")

    try:
        await wait(lambda: spk.stream is not None and mic.latency > 0, LIVE_TIMEOUT_S, "opening the audio streams")
        t_live = time.perf_counter()
        await asyncio.sleep(SETTLE_S_ECHO + NOISE_S)
        t_play = time.perf_counter()
        await spk.inbox.put(TTSAudio(1, reply))
        await spk.inbox.put(Control(1, "reply_end"))
        await wait(lambda: len(spk.replies) >= 1, len(reply) / TTS_SR + 15, "playback")
        await asyncio.sleep(0.5)
        first_audio = spk.replies[0]["first_audio"]
        if first_audio is None:
            raise CalibrationError("the speaker never produced audio")
    finally:
        for t in tasks:
            t.cancel()
    return {**split_frames(frames, t_live, t_play), "first_audio": first_audio, "out_env": envelope(reply)}


def load_echo_reply(args) -> np.ndarray:
    reply = np.load(args.reply) if args.reply else real_reply()
    reply = np.asarray(reply, dtype=np.float32)[: MAX_REPLY_S * TTS_SR]
    if len(reply) < MIN_REPLY_S * TTS_SR:
        raise CalibrationError(f"reply is {len(reply) / TTS_SR:.1f} s, need at least {MIN_REPLY_S} s")
    return reply


def calibrate_echo(args) -> None:
    try:
        if args.fake:
            reply, clips = synthetic_reply(MAX_REPLY_S), [user_clip(True)]
            rec = record_fake(reply)
        else:
            refuse_if_busy()
            reply = load_echo_reply(args)
            device = select_audio_device()
            clips = load_clips(DEFAULT_CLIPS)
            print(f"playing a {len(reply) / TTS_SR:.0f} s reply at the current system volume, stay silent ({NOISE_S} s of silence first)", flush=True)
            rec = asyncio.run(asyncio.wait_for(record_real(reply, device), LIVE_TIMEOUT_S + NOISE_S + 3 * len(reply) / TTS_SR + 60))
        result = analyze(rec, speech_rms(clips))
    except CalibrationError as e:
        sys.exit(f"echo calibration failed: {e}")
    lines = headroom_lines(result["headroom_dB"])
    print(f"leak {result['leak_db']:.1f} dB over the noise floor, rho median {result['rho_p50']:.3f} p99.9 {result['rho_p999']:.3f}, "
          f"delay {result['delay_ms']:.0f} ms (corr {result['delay_corr']:.2f}), headroom {result['headroom_dB']:.1f} dB")
    for line in [*result["warnings"], *lines]:
        print(line, flush=True)
    line = f"echo_k = {result['echo_k']:.4g}"
    written = args.write and result["headroom_dB"] >= 0
    if args.write and not written:
        print("not written: barge-in is impossible at this volume, fix the volume and rerun")
    if written:
        try:
            line = set_echo_k(Path(args.companions), result["echo_k"])
        except CalibrationError as e:
            sys.exit(f"echo calibration failed: {e}")
        print(f"wrote {line} to {args.companions}")
    elif not args.write:
        print(f"recommended: {line}   (add under [audio], or rerun with --write)")
    out = RESULTS_DIR / (args.out or ECHO_JSON)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({**result, "messages": lines, "written": written, "fake": bool(args.fake)}, indent=2))
    print(f"wrote {out}")
    if result["headroom_dB"] < 0:
        sys.exit(1)


async def drive(rig: Rig, body):
    rig.task = asyncio.create_task(rig.pipe.run())
    try:
        if not rig.fake:
            await rig.until(lambda: rig.spk.stream is not None and (rig.auto or rig.mic.latency > 0), 10)
            print(rig.startup_line(), flush=True)
        return await body
    finally:
        rig.task.cancel()


async def run_fake(args, rng: random.Random, result: dict, cue=None) -> dict:
    knobs = {"think": THINK_S, "gap": 0.1 if args.false_trigger else GAP_S}
    rig = Rig(fake_fns(knobs), None, True, knobs=knobs)

    async def body():
        if args.auto_trials is None:
            await feed(rig, [QUIET] * PREROLL)
        if args.false_trigger:
            return await false_trigger(rig, args, result, cue or fake_burst)
        if args.auto_trials is not None:
            knobs["piece"] = FAKE_AUTO_TIMING["piece"]
            rig.turn.fn = lambda audio, sr: not audio[-4 * FRAME :].any()
            clips = usable_clips(["fake_0", "fake_1"], fake_clips(), FAKE_AUTO_TIMING)
            return await auto_run(rig, args, rng, clips, FAKE_AUTO_TIMING, result)
        return await trials(rig, args, rng, fake_cue, result)

    return await drive(rig, body())


async def run_device(args, rng: random.Random, fns: dict, profile, device, result: dict, clips=None) -> dict:
    if args.auto_trials is not None:
        rig = Rig(fns, profile, False, device=device, auto=True)
        return await drive(rig, auto_run(rig, args, rng, clips, AUTO_TIMING, result))
    rig = Rig(fns, profile, False, device=device)
    return await drive(rig, false_trigger(rig, args, result) if args.false_trigger else trials(rig, args, rng, device_cue, result))


def main() -> None:
    parser = argparse.ArgumentParser(description="L2 barge-in: fake chain, device calibration, false-trigger check, interruption trials")
    parser.add_argument("--fake", action="store_true", help="sim speaker and stand-in models, mic driven by fed frames (needs --trials, --auto-trials or --false-trigger)")
    parser.add_argument("--trials", type=int)
    parser.add_argument("--auto-trials", type=int, nargs="?", const=30, help="unattended: recorded clips injected as mic frames, real models and speaker (default 30)")
    parser.add_argument("--calibrate", action="store_true")
    parser.add_argument("--calibrate-echo", action="store_true", help="play one reply through the device, measure the leak into the mic, recommend echo_k")
    parser.add_argument("--write", action="store_true", help="with --calibrate-echo: write echo_k into the [audio] table of --companions")
    parser.add_argument("--reply", type=Path, help="with --calibrate-echo: .npy of a 24 kHz float32 reply (default data/leak/reply.npy, rendered once if missing)")
    parser.add_argument("--companions", type=Path, default=DEFAULT_COMPANIONS, help="with --write: companions.toml to update")
    parser.add_argument("--aec", action="store_true", help="load module-echo-cancel (webrtc) for the run and restore afterwards (real device only; modes that inject the mic from clips do not measure cancellation)")
    parser.add_argument("--false-trigger", action="store_true")
    parser.add_argument("--replies", type=int, default=30)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--voice", default="pritam", help="profile name under resona_base/profiles/")
    parser.add_argument("--out", type=Path, help="json path; relative paths are under eval/results/")
    args = parser.parse_args()
    if sum([args.calibrate, args.calibrate_echo, args.false_trigger, args.trials is not None, args.auto_trials is not None]) != 1:
        parser.error("choose exactly one of --calibrate, --calibrate-echo, --false-trigger, --trials N, --auto-trials N")
    if args.fake and args.calibrate:
        parser.error("--fake works with --trials, --auto-trials, --false-trigger or --calibrate-echo only")
    if args.write and not args.calibrate_echo:
        parser.error("--write needs --calibrate-echo")
    if args.aec and args.fake:
        parser.error("--aec needs the real device, not --fake")

    rng = random.Random(args.seed)
    result: dict = {}
    session = AecSession() if args.aec else None
    if session:
        signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(143))
    try:
        if session:
            refuse_if_busy()
            try:
                print(f"aec: on ({session.start()})", flush=True)
            except AecError as e:
                sys.exit(f"aec failed: {e}")
        if args.calibrate_echo:
            calibrate_echo(args)
        elif args.calibrate:
            result.update(asyncio.run(calibrate()))
        elif args.fake:
            asyncio.run(run_fake(args, rng, result))
        else:
            refuse_if_busy()
            device = select_audio_device()
            clips = None
            if args.auto_trials is not None:
                clips = usable_clips(DEFAULT_CLIPS, load_clips(DEFAULT_CLIPS), AUTO_TIMING)
            from resona_base import VoiceProfile

            fns, profile = real_fns(), VoiceProfile.load(PROFILES_DIR / f"{args.voice}.pt")
            warmup(fns, profile)
            asyncio.run(run_device(args, rng, fns, profile, device, result, clips))
    finally:
        if session:
            session.stop()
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
