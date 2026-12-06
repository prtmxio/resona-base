import argparse
import asyncio
import dataclasses
import math
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from resona_live.aec import AecError, AecSession
from resona_live.audio import select_audio_device
from resona_live.companions import AudioConfig, load_audio, load_companions
from resona_live.frames import MIC_SR, TTS_SR, Control, Interrupt, LLMText, Transcript, TTSAudio, TurnEnd
from resona_live.pipeline import Pipeline
from resona_live.processors.asr import ASR, RETRY_PROMPT, hinglish_call
from resona_live.processors.llm import LLM
from resona_live.processors.mic import FRAME, MIN_FRAMES, SPEECH_RMS, MicSource
from resona_live.processors.speaker import Speaker
from resona_live.processors.tts import TTS, load_profile
from resona_live.processors.turn import Turn, rms
from resona_live.processors.vad import FrameVad
from resona_live.processors.voiceid import VOICE_FILE, VoiceId

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_COMPANIONS = ROOT / "companions.toml"
BUSY_PATTERN = r"resona_live\.app|run_l[0-9]|bench_|warmup"
GPU_BUSY_MIB = 300
WARMUP_TIMEOUT_S = 180
AEC_DRAIN_SLACK_S = 10
READY_TIMEOUT_S = 10
NOISE_MARGIN_DB = 10


def _voice(audio):
    # the voice check turns on by itself once a voice print exists; --no-verify or [audio] verify = false switches it off
    if not audio.verify or not VOICE_FILE.is_file():
        return None
    print(f"voice check: on ({VOICE_FILE.name})", flush=True)
    return VoiceId.load()


class App:
    def __init__(self, companions, fns=None, device=None, speaker=None, live_mic=True, audio=None):
        fns = fns or {}
        self.audio = audio = audio or AudioConfig()
        self.warm_audio = None
        self.companions, self.active, self.pending = companions, companions[0], None
        self.stop = asyncio.Event()
        self.gate = asyncio.Event()
        self.gate.set()
        pools = {k: ThreadPoolExecutor(max_workers=1) for k in ("turn", "asr", "llm", "tts")}
        self.spk = (speaker or (lambda g: Speaker(g, device=device)))(self.gate)
        self.spk.level.tail_s = audio.echo_tail_ms / 1000
        min_frames = math.ceil(audio.speaking_min_ms * MIC_SR / 1000 / FRAME)
        self.mic = MicSource(
            self.gate, device=device, level=self.spk.level, echo_k=audio.echo_k, half_duplex=audio.half_duplex,
            smooth=audio.smooth, speaking_min_frames=max(MIN_FRAMES, min_frames), ref_window_s=audio.ref_window_ms / 1000,
            vad=FrameVad() if audio.vad and live_mic else None, vad_idle=audio.vad_idle, vad_speaking=audio.vad_speaking,
            speech_rms=audio.speech_rms, voice=_voice(audio) if live_mic else None,
            verify_idle=audio.verify_idle, verify_speaking=audio.verify_speaking,
        )
        self.turn = Turn(pools["turn"], fns.get("turn"), gate=self.gate)
        self.asr = ASR(pools["asr"], fns.get("asr"), retry_prompt=None if "asr" in fns else RETRY_PROMPT)
        self.asr.hinglish = self.asr.default_fn and self.active.language == "hi-romanized"
        self.llm = LLM(pools["llm"], fns.get("llm"))
        base = self.llm.fn
        # runs on the loop thread at reply start: persona prepended and history capped on a copy
        self.llm.fn = lambda messages: base(self.active.prompt(messages))
        self.llm.messages = self.active.messages
        self.tts = TTS(pools["tts"], self.active.profile, self.active.language, fn=fns.get("tts"))
        self.pipe = Pipeline(self.mic, self.turn, self.asr, self.llm, self.tts, self.spk)
        self.mic.broadcast = self.spk.report = self.pipe.broadcast
        if not live_mic:
            self.mic.run = self.mic.listen

    def _listing(self) -> str:
        return "\n".join(f"  {i}. {c.name} ({c.language})" for i, c in enumerate(self.companions, 1))

    def command(self, line: str) -> None:
        # not thread-safe: other threads must go through loop.call_soon_threadsafe
        word = line.strip().lower()
        if word in ("quit", "exit", "q"):
            self.stop.set()
            return
        target = next(
            (c for i, c in enumerate(self.companions, 1) if word in (str(i), c.name.lower())), None
        )
        if target is None:
            print(self._listing(), flush=True)
        elif target is self.active:
            self.pending = None
        else:
            self.pending = target
            if not self._idle():
                print(f"-> switching to {target.name} after this reply", flush=True)

    def _idle(self) -> bool:
        return self.gate.is_set() and not self.mic.listening

    def try_switch(self) -> bool:
        if self.pending is None or not self._idle():
            return False
        c, self.pending = self.pending, None
        self.active = c
        self.tts.profile, self.tts.language = c.profile, c.language
        self.llm.messages = c.messages
        # idle means no live reply; a stray heard report for the old reply_turn must not pop the new list
        self.llm.reply_turn, self.llm.reply, self.llm.unheard = None, [], False
        self.asr.carry = ""
        self.asr.hinglish = self.asr.default_fn and c.language == "hi-romanized"
        print(f"-> now talking to {c.name} ({c.language})", flush=True)
        return True

    async def _watch(self) -> None:
        while True:
            self.try_switch()
            await asyncio.sleep(0.05)

    async def run(self) -> None:
        pipe = asyncio.create_task(self.pipe.run())
        watcher = asyncio.create_task(self._watch())
        stopper = asyncio.create_task(self.stop.wait())
        try:
            await asyncio.wait({pipe, watcher, stopper}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for t in (pipe, watcher, stopper):
                t.cancel()
            await asyncio.gather(pipe, watcher, stopper, return_exceptions=True)
        for t in (pipe, watcher):
            if t.done() and not t.cancelled() and t.exception():
                exc = t.exception()
                if isinstance(exc, ExceptionGroup) and len(exc.exceptions) == 1:
                    exc = exc.exceptions[0]
                raise exc


async def warmup(app: App) -> None:
    loop = asyncio.get_running_loop()
    zeros = np.zeros(MIC_SR, dtype=np.float32)  # 1 s of silence, (16000,)

    def llm() -> None:
        gen = app.llm.fn([{"role": "user", "content": "hi"}])
        try:
            next(gen, None)
        finally:
            gen.close()

    def tts(c) -> None:
        # a draw can come back empty at random ("No valid speech tokens"); that is not a load failure
        for attempt in range(3):
            try:
                chunks = [np.asarray(a, dtype=np.float32) for a in app.tts.fn("Hello there, it is nice to meet you.", c.profile, c.language)]
                if c is app.active and chunks:
                    app.warm_audio = np.concatenate(chunks)  # list of (Ni,) float32 -> (sum Ni,) float32
                return
            except ValueError as e:
                if "No valid speech tokens" not in str(e) or attempt == 2:
                    raise

    steps = [
        ("turn", app.turn.pool, lambda: app.turn.fn(zeros, MIC_SR)),
        ("asr", app.asr.pool, lambda: app.asr.fn(zeros, MIC_SR, None)),
        ("llm", app.llm.pool, llm),
    ]
    if app.mic.voice is not None:
        steps.append(("voice", app.asr.pool, lambda: app.mic.voice.score(zeros)))
    if any(c.language == "hi-romanized" for c in app.companions) and app.asr.default_fn:
        steps.append(("asr hinglish", app.asr.pool, lambda: hinglish_call(app.asr.fn, zeros)))
    first_per_language: dict[str, object] = {}
    for c in app.companions:
        first_per_language.setdefault(c.language, c)
    for language, c in first_per_language.items():
        steps.append((f"tts {language}", app.tts.pool, lambda c=c: tts(c)))
    for name, pool, call in steps:
        t0 = time.perf_counter()
        try:
            await asyncio.wait_for(loop.run_in_executor(pool, call), WARMUP_TIMEOUT_S)
        except TimeoutError:
            raise RuntimeError(f"warmup {name} timed out after {WARMUP_TIMEOUT_S} s") from None
        except Exception as e:
            raise RuntimeError(f"warmup {name} failed: {type(e).__name__}: {e}") from e
        print(f"warm {name} {time.perf_counter() - t0:.1f}s", flush=True)


def _other_processes() -> list[str]:
    mine, pid = set(), os.getpid()
    while pid > 1:
        mine.add(pid)
        pid = int(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[1])
    out = subprocess.run(["pgrep", "-af", BUSY_PATTERN], capture_output=True, text=True).stdout
    return [line for line in out.splitlines() if int(line.split()[0]) not in mine]


def _gpu_used_mib() -> int | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        ).stdout
        return max(int(x) for x in out.split())
    except (FileNotFoundError, subprocess.TimeoutExpired, ValueError):
        return None


def refuse_if_busy() -> None:
    others = _other_processes()
    if others:
        sys.exit("refusing to start, other resona processes are alive:\n" + "\n".join(others))
    used = _gpu_used_mib()
    if used is not None and used > GPU_BUSY_MIB:
        sys.exit(f"refusing to start, GPU already uses {used} MiB (limit {GPU_BUSY_MIB} MiB); free it first")


def _record(device) -> np.ndarray | None:
    import sounddevice as sd

    try:
        rec = sd.rec(MIC_SR, samplerate=MIC_SR, channels=1, dtype="float32", device=device)
        sd.wait()
    except sd.PortAudioError:
        return None
    return rec[:, 0]  # (MIC_SR, 1) -> (MIC_SR,)


def noise_check(device, record=_record, threshold: float = SPEECH_RMS) -> None:
    samples = record(device)
    if samples is None:
        return
    frames = samples[: len(samples) // FRAME * FRAME].reshape(-1, FRAME)  # (N,) -> (N // FRAME, FRAME)
    loudest = max(rms(f) for f in frames)
    if loudest * 10 ** (NOISE_MARGIN_DB / 20) >= threshold:
        print(
            f"warning: room noise peaks at rms {loudest:.4f}, within {NOISE_MARGIN_DB} dB of the "
            f"speech threshold {threshold}; the mic may trigger on noise",
            file=sys.stderr,
        )


def _tap(proc, fn) -> None:
    orig = proc.push

    async def push(frame):
        fn(frame)
        await orig(frame)

    proc.push = push


def _read_stdin(app: App, loop: asyncio.AbstractEventLoop, stdin) -> None:
    try:
        for line in stdin:
            loop.call_soon_threadsafe(app.command, line)
        if stdin.isatty():
            loop.call_soon_threadsafe(app.command, "quit")
    except RuntimeError:  # loop already closed at shutdown
        pass


def echo_line(audio: AudioConfig) -> str:
    if audio.echo_k is None:
        return "echo k=not calibrated (aec on)" if audio.aec else "echo k=not calibrated (tail guard only; run calibrate)"
    return f"echo k={audio.echo_k}"


async def aec_warmup(app: App) -> None:
    n0 = len(app.spk.replies)
    half_duplex, app.mic.half_duplex = app.mic.half_duplex, True
    try:
        n = round(app.audio.aec_warmup_s * TTS_SR)
        if app.warm_audio is None or not len(app.warm_audio):
            raise RuntimeError("no warm-up phrase was synthesised")
        looped = np.tile(app.warm_audio, math.ceil(n / len(app.warm_audio)))[:n]  # (L,) -> (reps * L,) -> (n,)
        print(f"aec: warming up for {app.audio.aec_warmup_s:g} s", flush=True)
        app.gate.clear()
        await app.spk.inbox.put(TTSAudio(app.mic.turn, looped))
        await app.spk.inbox.put(Control(app.mic.turn, "reply_end"))
        deadline = time.perf_counter() + app.audio.aec_warmup_s + AEC_DRAIN_SLACK_S
        while not (app.gate.is_set() and len(app.spk.replies) > n0):
            if time.perf_counter() > deadline:
                raise TimeoutError("playback did not drain")
            await asyncio.sleep(0.02)
        del app.spk.replies[n0:]
    except Exception as e:
        print(f"warning: aec warm-up skipped ({type(e).__name__}: {e})", flush=True)
        app.gate.set()
    finally:
        app.mic.half_duplex = half_duplex


CLIP_DIR = Path(tempfile.gettempdir()) / "resona_debug_clips"


def _debug(app: App) -> None:
    broadcast = app.pipe.broadcast

    def traced(frame):
        if isinstance(frame, Interrupt):
            print(f"[debug] interrupt turn {frame.turn}: mic fired while the app was busy", flush=True)
        elif isinstance(frame, Control) and frame.name == "heard":
            print(f"[debug] heard {frame.value[1]} sentence(s) of reply {frame.value[0]}", flush=True)
        broadcast(frame)

    app.mic.broadcast = app.spk.report = traced
    CLIP_DIR.mkdir(parents=True, exist_ok=True)

    def clip(frame):
        if not isinstance(frame, TurnEnd):
            return
        x = frame.samples
        rms = float(np.sqrt(np.mean(x**2))) if len(x) else 0.0
        peak = float(np.abs(x).max()) if len(x) else 0.0
        path = CLIP_DIR / f"turn{frame.turn:03d}.wav"
        with wave.open(str(path), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(MIC_SR)
            w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())  # (N,) float32 -> (N,) int16 little-endian
        print(f"[debug] clip turn {frame.turn}: {len(x) / MIC_SR:.1f} s rms {rms:.3f} peak {peak:.2f} -> {path}", flush=True)

    _tap(app.turn, clip)
    app.tts.log = lambda msg: print(f"[debug] {msg}", flush=True)


async def _session(app: App, stdin, live_mic: bool) -> None:
    loop = asyncio.get_running_loop()
    await warmup(app)
    _tap(app.asr, lambda f: print(f"you: {f.text}", flush=True) if isinstance(f, Transcript) else None)
    _tap(app.llm, lambda f: print(f"{app.active.name}: {f.text}", flush=True) if isinstance(f, LLMText) else None)
    if getattr(app, "debug", False):
        _debug(app)
    task = asyncio.create_task(app.run())
    try:
        deadline = time.perf_counter() + READY_TIMEOUT_S
        while not task.done() and live_mic and not (app.spk.stream is not None and app.mic.latency > 0):
            if time.perf_counter() > deadline:
                raise RuntimeError(f"audio streams did not open within {READY_TIMEOUT_S} s")
            await asyncio.sleep(0.05)
        if not task.done():
            if app.audio.aec and app.audio.aec_warmup_s > 0:
                await aec_warmup(app)
            print(echo_line(app.audio), flush=True)
            names = "  ".join(f"{i}) {c.name}" for i, c in enumerate(app.companions, 1))
            print(f"ready: {names}", flush=True)
            print("type a number or a name to switch, 'quit' to exit", flush=True)
            threading.Thread(target=_read_stdin, args=(app, loop, stdin), daemon=True).start()
        await task
    finally:
        task.cancel()


def _run(args, fns=None, speaker=None, live_mic=True, stdin=None, aec_session=None) -> int:
    refuse_if_busy()
    path = Path(args.companions)
    if not path.is_file():
        sys.exit(f"{path}: companions file not found; copy companions.example.toml to companions.toml and edit it")
    # wiring only: profiles live in the sibling resona_base project, RESONA_PROFILES_DIR overrides
    profiles_dir = os.environ.get("RESONA_PROFILES_DIR") or ROOT.parent / "resona_base" / "profiles"
    try:
        companions = load_companions(path, load_profile, profiles_dir=profiles_dir)
    except ValueError as e:
        sys.exit(str(e))
    try:
        audio = load_audio(path)
    except ValueError as e:
        sys.exit(str(e))
    if args.echo_k is not None:
        audio = dataclasses.replace(audio, echo_k=args.echo_k)
    if args.half_duplex:
        audio = dataclasses.replace(audio, half_duplex=True)
    if args.no_verify:
        audio = dataclasses.replace(audio, verify=False)
    if args.no_vad:
        audio = dataclasses.replace(audio, vad=False)
    if args.speech_rms is not None:
        audio = dataclasses.replace(audio, speech_rms=args.speech_rms)
    if args.aec:
        audio = dataclasses.replace(audio, aec=True)
    if args.aec_warmup is not None:
        audio = dataclasses.replace(audio, aec_warmup_s=args.aec_warmup)
    session = None
    if audio.aec:
        session = aec_session or AecSession()
        try:
            print(f"aec: on ({session.start()})", flush=True)
        except AecError as e:
            sys.exit(f"aec failed: {e}")
    try:
        device = select_audio_device()
        if live_mic:
            noise_check(device, threshold=audio.speech_rms)
        app = App(companions, fns=fns, device=device, speaker=speaker, live_mic=live_mic, audio=audio)
        app.debug = getattr(args, "debug", False)
        asyncio.run(_session(app, stdin or sys.stdin, live_mic))
    finally:
        if session is not None:
            session.stop()
    return 0


def _guarded(fn) -> int:
    try:
        return fn()
    except SystemExit as e:
        if isinstance(e.code, str):
            print(e.code, file=sys.stderr)
            return 1
        return e.code or 0
    except KeyboardInterrupt:
        return 130
    except Exception as e:
        print(f"error: {type(e).__name__}: {e}", file=sys.stderr)
        traceback.print_exc()
        return 1


def _positive(text: str) -> float:
    value = float(text)
    if not 0 < value <= 100:
        raise argparse.ArgumentTypeError("must be in (0, 100]")
    return value


def _non_negative(text: str) -> float:
    value = float(text)
    if not 0 <= value <= 30:
        raise argparse.ArgumentTypeError("must be in [0, 30]")
    return value


def main(argv=None) -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    parser = argparse.ArgumentParser(prog="resona_live.app")
    parser.add_argument("--companions", default=DEFAULT_COMPANIONS)
    parser.add_argument("--echo-k", type=_positive, help="echo threshold multiplier; overrides [audio] echo_k")
    parser.add_argument("--half-duplex", action="store_true", help="ignore the mic while the reply plays (no barge-in)")
    parser.add_argument("--aec", action="store_true", help="load PipeWire/Pulse module-echo-cancel (webrtc) for the session; overrides [audio] aec")
    parser.add_argument("--aec-warmup", type=_non_negative, help="seconds of warm-up audio played before ready so the canceller adapts (0 = off)")
    parser.add_argument("--no-vad", action="store_true", help="detect speech by loudness only (no Silero VAD)")
    parser.add_argument("--no-verify", action="store_true", help="ignore an enrolled voice print: any speech can start a turn")
    parser.add_argument("--speech-rms", type=_positive, help="loudness floor for speech; overrides [audio] speech_rms")
    parser.add_argument("--debug", action="store_true", help="print interrupts, heard counts and TTS redraws/drops")
    args = parser.parse_args(argv)
    # SIGINT is handled by asyncio.run (KeyboardInterrupt); SIGTERM must also unwind through _run's finally so the aec module is unloaded
    signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(143))
    code = 1
    try:
        code = _guarded(lambda: _run(args))
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)


if __name__ == "__main__":
    main()
