import argparse
import asyncio
import errno
import itertools
import json
import os
import signal
import socket
import sys
import tempfile
import threading
import time
import tomllib
import traceback
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from run_l1 import DEFAULT_CLIPS, PROFILES_DIR, REPLY_TIMEOUT_S, fake_clips, load_clips, real_fns, tap
from run_l2 import AUTO_TIMING, FAKE_AUTO_TIMING, REPLY, RESULTS_DIR, until, usable_clips

from resona_live.aec import AecError, AecSession
from resona_live.app import ROOT, App, _guarded, refuse_if_busy, warmup
from resona_live.audio import select_audio_device
from resona_live.companions import RULES, cap, load_companions
from resona_live.frames import MIC_SR, TTS_SR, Transcript, TTSAudio, TurnEnd
from resona_live.processors.llm import CUT_OFF
from resona_live.processors.mic import FRAME
from resona_live.processors.speaker import SimSpeaker
from resona_live.processors.tts import load_profile
from resona_live.processors.turn import MAX_S

QUIT_TIMEOUT_S = 3
FAKE_PIECE_S = 0.25
FAKE_THINK_S = 0.05
BARGE_DELAY_S = 0.3
SWITCH_TIMEOUT_S = 2


class StepFailed(Exception):
    pass


def deny_network() -> list:
    # python-layer evidence only: counts connect()/connect_ex() on INET sockets made through the socket module,
    # not connections from native code that bypasses it
    attempts: list = []

    def guard(orig, fail):
        def wrapped(self, address, *a):
            if self.family in (socket.AF_INET, socket.AF_INET6):
                attempts.append(1)
                return fail()
            return orig(self, address, *a)

        return wrapped

    def refuse():
        raise ConnectionRefusedError("network denied")

    socket.socket.connect = guard(socket.socket.connect, refuse)
    socket.socket.connect_ex = guard(socket.socket.connect_ex, lambda: errno.ECONNREFUSED)
    return attempts


def fake_fns() -> dict:
    asr_calls = itertools.count()

    def llm(messages):
        time.sleep(FAKE_THINK_S)
        yield from REPLY

    def tts(text, profile, language):
        yield np.zeros(int(TTS_SR * FAKE_PIECE_S), dtype=np.float32)

    return {"turn": lambda audio, sr: not audio[-4 * FRAME :].any(),
            "asr": lambda audio, sr, lang: f"u{next(asr_calls)}", "llm": llm, "tts": tts}


def fake_companions(path: Path) -> list:
    with open(path, "rb") as f:
        entries = tomllib.load(f)["companion"]
    language = {e["profile"]: e["language"] for e in entries}
    with tempfile.TemporaryDirectory() as d:
        for e in entries:
            (Path(d) / f"{e['profile']}.pt").write_bytes(b"")
        return load_companions(path, lambda p: SimpleNamespace(id=p.stem, ref_language=language[p.stem]), profiles_dir=d)


def user(text):
    return {"role": "user", "content": text}


def assistant(text):
    return {"role": "assistant", "content": text}


def norm(messages: list[dict]) -> list[dict]:
    return [{**m, "content": " ".join(m["content"].split())} for m in messages]


def check_messages(calls: list[dict], companions: list, texts: list[str]) -> list[str]:
    errors, hist = [], {}
    if len(calls) != len(texts):
        errors.append(f"{len(calls)} llm calls for {len(texts)} transcripts")
    for i, (call, text) in enumerate(zip(calls, texts)):
        c = companions[call["companion"]]
        persona = [user(f"In this conversation you are {c.name}. {c.personality} {RULES}".strip()), assistant("Okay.")]
        if call["messages"][:2] != persona:
            errors.append(f"call {i}: persona pair is not first")
        prev = hist.get(call["companion"])
        if prev is None:
            options = [[user(text)]]
        else:
            h, sentences = prev
            options = [[*h, assistant(" ".join(sentences[:n]) + ("" if n == len(sentences) else CUT_OFF)), user(text)] for n in range(1, len(sentences) + 1)]
            options.append([*h, assistant(CUT_OFF.strip()), user(text)])
            options.append([*h[:-1], user(f"{h[-1]['content']} {text}")])
        match = next((o for o in options if norm(cap(o)) == norm(call["messages"][2:])), None)
        if match is None:
            errors.append(f"call {i}: history does not match any expected list")
            match = options[0]
        hist[call["companion"]] = (match, call["sentences"])
    return errors


class Scenario:
    def __init__(self, fns: dict, clips: list, tail_frames: int, fake: bool):
        self.app, self.fake, self.tail = None, fake, tail_frames
        self.clips = itertools.cycle(clips)
        self.blocks: deque = deque()
        self.task, self.feeder_task, self.recording = None, None, False
        self.calls, self.texts, self.synth, self.turn_ends, self.audio_at, self.applied = [], [], [], [], [], []
        llm_fn, tts_fn = fns["llm"], fns["tts"]

        def llm_spy(messages):
            rec = {"companion": None, "messages": [dict(m) for m in messages], "sentences": []}
            if self.recording:
                rec["companion"] = self.app.companions.index(self.app.active)
                self.calls.append(rec)
            gen = llm_fn(messages)
            try:
                for s in gen:
                    rec["sentences"].append(s)
                    yield s
            finally:
                gen.close()

        def tts_spy(text, profile, language):
            if self.recording:
                self.synth.append((profile, language))
            return tts_fn(text, profile, language)

        self.fns = {**fns, "llm": llm_spy, "tts": tts_spy}

    def attach(self, app: App) -> None:
        self.app = app
        tap(app.turn, lambda f: self.turn_ends.append("cap" if len(f.samples) >= MAX_S * MIC_SR else "smart_turn")
            if isinstance(f, TurnEnd) else None)
        tap(app.asr, lambda f: self.texts.append(f.text) if isinstance(f, Transcript) else None)
        tap(app.tts, lambda f: self.audio_at.append(time.perf_counter()) if isinstance(f, TTSAudio) else None)
        switch = app.try_switch

        def switch_spy():
            idle = app._idle()
            ok = switch()
            if ok:
                self.applied.append({"idle": idle, "replies": len(app.spk.replies)})
            return ok

        app.try_switch = switch_spy

    async def feeder(self) -> None:
        nxt = time.perf_counter()
        while True:
            block, mark = self.blocks.popleft() if self.blocks else (np.zeros(FRAME, dtype=np.float32), None)
            self.app.mic.frames.put_nowait((block, time.perf_counter()))
            if mark is not None:
                mark["t"] = time.perf_counter()
            nxt += FRAME / MIC_SR
            await asyncio.sleep(max(0.0, nxt - time.perf_counter()))

    def say(self) -> dict:
        _, frames = next(self.clips)
        mark: dict = {}
        speech = len(frames) - self.tail
        self.blocks.extend((b, mark if i == speech - 1 else None) for i, b in enumerate(frames))
        return mark

    def feeder_alive(self) -> None:
        if self.feeder_task.done():
            self.feeder_task.result()
            raise RuntimeError("feeder stopped")

    async def wait(self, pred, timeout: float = REPLY_TIMEOUT_S, what: str = "condition") -> None:
        if not await until(lambda: self.feeder_alive() or pred(), timeout, self.task):
            raise StepFailed(f"{what} not reached within {timeout} s")

    async def settled(self, replies: int) -> None:
        await self.wait(lambda: len(self.app.spk.replies) >= replies and self.app._idle(), what="reply end")

    def row(self, label: str, mark: dict, ok: bool, start: dict, **checks) -> dict:
        first = next((t for t in self.audio_at[start["audio"] :] if "t" in mark and t >= mark["t"]), None)
        synth = self.synth[start["synth"] :]
        c = self.app.companions[start["companion"]]
        return {
            "step": label, "companion": start["companion"], "replied": ok,
            "ended_by": self.turn_ends[start["turns"] :],
            "synth_calls": len(synth), "synth_ok": bool(synth) and all(s == (c.profile, c.language) for s in synth),
            "latency_ms": None if first is None else (first - mark["t"]) * 1000,
            **checks,
        }

    def begin(self) -> dict:
        a = self.app
        return {"audio": len(self.audio_at), "synth": len(self.synth), "turns": len(self.turn_ends),
                "replies": len(a.spk.replies), "applied": len(self.applied), "companion": a.companions.index(a.active)}

    async def reply(self, label: str, after_switch: bool = False) -> dict:
        s = self.begin()
        mark = self.say()
        await self.settled(s["replies"] + 1)
        return {**self.row(label, mark, True, s), "first_after_switch": after_switch}

    async def switch_mid_reply(self) -> dict:
        a, s = self.app, self.begin()
        target = a.companions[(s["companion"] + 1) % len(a.companions)]
        mark = self.say()
        await self.wait(lambda: len(self.audio_at) > s["audio"], what="first audio")
        was_busy = not a._idle()
        a.command(str(a.companions.index(target) + 1))
        queued = a.pending is target and a.active is a.companions[s["companion"]]
        await self.settled(s["replies"] + 1)
        await self.wait(lambda: a.active is target, SWITCH_TIMEOUT_S, "switch applied")
        entry = self.applied[s["applied"] :]
        after_reply = bool(entry) and entry[0]["idle"] and entry[0]["replies"] >= s["replies"] + 1
        return {**self.row("switch_mid_reply", mark, True, s), "first_after_switch": False,
                "was_busy": was_busy, "queued_not_applied": queued, "applied_after_reply_end": after_reply}

    async def barge_in(self) -> dict:
        s = self.begin()
        first = self.say()
        await self.wait(lambda: len(self.audio_at) > s["audio"], what="first audio")
        await asyncio.sleep(BARGE_DELAY_S)
        precondition = not self.app.gate.is_set()
        if precondition:
            mark = self.say()
        else:
            print("barge_in: reply already finished before the clip, too short to test", flush=True)
        await self.settled(s["replies"] + (2 if precondition else 1))
        cut = [r["interrupted"] for r in self.app.spk.replies[s["replies"] :]]
        return {**self.row("barge_in", mark if precondition else first, True, s), "first_after_switch": False,
                "barge_precondition_ok": precondition, "too_short_to_test": not precondition, "interrupted": any(cut)}

    async def switch_at_idle(self, target) -> dict:
        a, s = self.app, self.begin()
        await self.wait(a._idle, what="idle")
        t0 = time.perf_counter()
        a.command(target.name.lower())
        await self.wait(lambda: a.active is target, SWITCH_TIMEOUT_S, "switch applied")
        entry = self.applied[s["applied"] :]
        return {"step": "switch_at_idle", "companion": s["companion"], "switched": True,
                "applied_at_idle": bool(entry) and entry[0]["idle"], "switch_ms": (time.perf_counter() - t0) * 1000}

    async def one_pass(self) -> list[dict]:
        a = self.app
        rows = [await self.reply("reply"), await self.switch_mid_reply(), await self.reply("reply", after_switch=True),
                await self.barge_in(), await self.switch_at_idle(a.companions[0])]
        rows.append(await self.reply("reply", after_switch=True))
        return rows


def median(values: list[float]) -> float | None:
    return float(np.median(values)) if values else None


def summarize(rows: list[dict], quit_s: float | None, pipeline_error: str | None, message_errors: list[str],
              attempts: list | None) -> dict:
    replies = [r for r in rows if "latency_ms" in r]
    plain = [r["latency_ms"] for r in replies if r["latency_ms"] is not None and not r.get("first_after_switch")]
    after = [r["latency_ms"] for r in replies if r["latency_ms"] is not None and r.get("first_after_switch")]
    checks = {
        "replies_ended": all(r["replied"] for r in replies),
        "synth_matches_active": all(r["synth_ok"] for r in replies),
        "messages_exact": not message_errors,
        "switch_queued_mid_reply": all(r["was_busy"] and r["queued_not_applied"] and r["applied_after_reply_end"] for r in rows if r["step"] == "switch_mid_reply"),
        "switches_applied_at_idle": all(r["switched"] and r["applied_at_idle"] for r in rows if r["step"] == "switch_at_idle"),
        "barge_in_interrupted": all(r["barge_precondition_ok"] and r["interrupted"] for r in rows if r["step"] == "barge_in"),
        "no_pipeline_exception": pipeline_error is None,
        "quit_within_3s": quit_s is not None and quit_s < QUIT_TIMEOUT_S,
    }
    if attempts is not None:
        checks["zero_inet_connect_attempts_python_layer"] = not attempts
    return {
        "checks": checks, "ok": all(checks.values()), "message_errors": message_errors, "pipeline_error": pipeline_error,
        "quit_s": quit_s, "inet_connect_attempts_python_layer": None if attempts is None else len(attempts),
        "latency_ms": {"reply": {"n": len(plain), "median": median(plain), "values": plain},
                       "first_after_switch": {"n": len(after), "median": median(after), "values": after}},
    }


async def drive(app: App, sc: Scenario, args, attempts) -> dict:
    sc.attach(app)
    sc.recording = True
    sc.task = asyncio.create_task(app.run())
    feeder = sc.feeder_task = asyncio.create_task(sc.feeder())
    rows, quit_s, error = [], None, None
    try:
        await asyncio.sleep(0.5)
        for rep in range(args.repeats):
            for r in await sc.one_pass():
                rows.append({"repeat": rep, **r})
                print(f"repeat {rep} {r['step']}: done", flush=True)
        t0 = time.perf_counter()
        app.command("quit")
        await asyncio.wait_for(sc.task, QUIT_TIMEOUT_S)
        quit_s = time.perf_counter() - t0
    except StepFailed as e:
        error = f"StepFailed: {e}"
        print(error, file=sys.stderr)
    except Exception as e:
        error = type(e).__name__
        traceback.print_exc()
    finally:
        feeder.cancel()
        sc.task.cancel()
    message_errors = check_messages(sc.calls, app.companions, sc.texts)
    return {"rows": rows, "turns_ended_by": {k: sc.turn_ends.count(k) for k in ("smart_turn", "cap")},
            **summarize(rows, quit_s, error, message_errors, attempts)}


async def run(args, attempts) -> int:
    if args.fake:
        companions = fake_companions(Path(args.companions or ROOT / "companions.example.toml"))
        timing = FAKE_AUTO_TIMING
        sc = Scenario(fake_fns(), usable_clips(["fake_0", "fake_1"], fake_clips(), timing), round(timing["tail"] * MIC_SR / FRAME), True)
        if len(companions) < 2:
            sys.exit("run_l3 needs at least two companions")
        app = App(companions, fns=sc.fns, speaker=SimSpeaker, live_mic=False)
    else:
        refuse_if_busy()
        path = Path(args.companions or ROOT / "companions.toml")
        profiles_dir = os.environ.get("RESONA_PROFILES_DIR") or PROFILES_DIR
        companions = load_companions(path, load_profile, profiles_dir=profiles_dir)
        if len(companions) < 2:
            sys.exit("run_l3 needs at least two companions")
        device = select_audio_device() if args.sink == "device" else None
        timing = AUTO_TIMING
        sc = Scenario(real_fns(), usable_clips(DEFAULT_CLIPS, load_clips(DEFAULT_CLIPS), timing), round(timing["tail"] * MIC_SR / FRAME), False)
        app = App(companions, fns=sc.fns, device=device, speaker=SimSpeaker if args.sink == "sim" else None, live_mic=False)
        await warmup(app)
    result = await drive(app, sc, args, attempts)
    result["args"] = {k: getattr(args, k) for k in ("fake", "auto", "sink", "repeats", "deny_network")}
    out = args.out if args.out.is_absolute() else RESULTS_DIR / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print(f"wrote {out}")
    print(json.dumps({"ok": result["ok"], "checks": result["checks"], "latency_ms_median": {
        k: v["median"] for k, v in result["latency_ms"].items()}}), flush=True)
    return 0 if result["ok"] else 1


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="L3 multi-companion scenario: replies, queued switch, barge-in, idle switch, quit")
    parser.add_argument("--fake", action="store_true", help="sim speaker and stand-in models")
    parser.add_argument("--auto", action="store_true", help="clips are fed as mic frames (required for real models)")
    parser.add_argument("--sink", choices=("sim", "device"), default="sim", help="real mode only: device plays to the speaker")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--deny-network", action="store_true", help="count and refuse inet connect attempts")
    parser.add_argument("--companions", type=Path)
    parser.add_argument("--aec", action="store_true", help="real mode: route output through the module-echo-cancel virtual sink for the run and restore afterwards (mic is injected from clips, so this does not measure cancellation)")
    parser.add_argument("--out", type=Path, help="json path; relative paths are under eval/results/ (default l3_<fake|real>.json)")
    args = parser.parse_args(argv)
    if not args.fake and not args.auto:
        parser.error("real mode needs --auto")
    if args.fake and args.sink == "device":
        parser.error("--sink device needs real mode")
    if args.aec and args.fake:
        parser.error("--aec needs real mode")
    args.out = args.out or Path(f"l3_{'fake' if args.fake else 'real'}.json")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    attempts = deny_network() if args.deny_network else None
    total_s = (60 if args.fake else 900) + args.repeats * (60 if args.fake else 6 * REPLY_TIMEOUT_S)

    def expire() -> None:
        print(f"watchdog: run exceeded {total_s} s, exiting", flush=True)
        if session:
            session.stop()
        os._exit(3)

    watchdog = threading.Timer(total_s, expire)
    watchdog.daemon = True
    watchdog.start()
    session = AecSession() if args.aec else None
    if session:
        signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(143))

    def go() -> int:
        if session:
            refuse_if_busy()
            try:
                print(f"aec: on ({session.start()})", flush=True)
            except AecError as e:
                sys.exit(f"aec failed: {e}")
        return asyncio.run(run(args, attempts))

    code = 1
    try:
        code = _guarded(go)
    finally:
        if session:
            session.stop()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)


if __name__ == "__main__":
    main()
