"""Count how often the mic's speech detector fires on recorded audio, energy-only vs Silero VAD + loudness floor.

usage: replay_detector.py [--clips DIR_OR_WAV ...] [--room WAV ...] [--speech-rms X]
  --clips: speech clips, each padded with 1 s of silence; one fire per clip is expected (idle thresholds only)
  --room:  long recordings that contain no speech from the user; every fire is a false trigger
"""
import argparse
import asyncio
import sys
import wave
from pathlib import Path

import numpy as np

from resona_live.processors.mic import FRAME, SPEECH_RMS, MicSource
from resona_live.processors.vad import FrameVad

QUIET_FRAMES = 20  # 0.5 s without speech ends the stand-in for the turn that follows a fire


def load(path: Path) -> np.ndarray:
    with wave.open(str(path)) as w:
        if w.getframerate() != 16000 or w.getnchannels() != 1:
            raise ValueError(f"{path}: need 16 kHz mono")
        return np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768  # (n,)


def fires(audio: np.ndarray, vad, speech_rms: float, voice=None) -> list[float]:
    src = MicSource(asyncio.Event(), vad=vad, speech_rms=speech_rms, voice=voice)
    out, in_turn, quiet = [], False, 0
    for i in range(0, len(audio) - FRAME + 1, FRAME):
        block = audio[i : i + FRAME]
        if vad is not None:
            vad.push(block)
        fired = src._voiced(block, i / 16000)
        if in_turn:
            quiet = quiet + 1 if src.voiced == 0 else 0
            in_turn = quiet < QUIET_FRAMES
            src.voiced = src.gap = 0
        elif fired:
            out.append(src.onset)
            in_turn, quiet = True, 0
            src.voiced = src.gap = 0
    return out


class CountingQueue(asyncio.Queue):
    consumed = 0

    async def get(self):
        item = await super().get()
        self.consumed += 1
        return item


async def accept_frame(audio: np.ndarray, vad, voice, speech_rms: float, **kw) -> int | None:
    """Drive MicSource.listen on the clip; return the frame index at which a turn was accepted, or None."""
    gate = asyncio.Event()
    gate.set()
    src = MicSource(gate, vad=vad, speech_rms=speech_rms, voice=voice, **kw)
    src.frames = CountingQueue()
    accepted = asyncio.Event()

    at = []

    async def push(frame):
        at.append(src.frames.consumed)
        accepted.set()

    src.push = push
    src.broadcast = lambda f: None
    for i in range(0, len(audio) - FRAME + 1, FRAME):
        src.frames.put_nowait((audio[i : i + FRAME], i / 16000))
    task = asyncio.create_task(src.listen())
    while not src.frames.empty() and not accepted.is_set():
        await asyncio.sleep(0)
    await asyncio.sleep(0.01)
    task.cancel()
    return at[0] if at else None


def voice_report(name: str, files, voice, vad_on: bool, speech_rms: float) -> None:
    pad = np.zeros(16000, np.float32)
    hits, delays = 0, []
    for p in files:
        a = np.concatenate([pad, load(p), pad])
        frame = asyncio.run(accept_frame(a, FrameVad() if vad_on else None, voice, speech_rms))
        if frame is not None:
            hits += 1
            delays.append(frame * FRAME / 16000 - 1.0)  # seconds after the clip starts
    med = f", median accept {np.median(delays):.2f} s after clip start" if delays else ""
    print(f"{name}: accepted {hits}/{len(files)}{med}")


def paths(items):
    for item in items:
        p = Path(item)
        yield from sorted(p.glob("*.wav")) if p.is_dir() else [p]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", nargs="*", default=[])
    ap.add_argument("--room", nargs="*", default=[])
    ap.add_argument("--speech-rms", type=float, default=SPEECH_RMS)
    ap.add_argument("--voice", help="voice print .npz: replay --clips and --others through the voice check")
    ap.add_argument("--others", nargs="*", default=[], help="clips of other speakers, expected to be rejected")
    args = ap.parse_args()
    if args.voice:
        from resona_live.processors.voiceid import VoiceId

        voice = VoiceId.load(args.voice)
        voice_report("your clips", list(paths(args.clips)), voice, True, args.speech_rms)
        voice_report("other voices", list(paths(args.others)), voice, True, args.speech_rms)
        return
    modes = {"energy": lambda: None, "vad+rms": FrameVad}
    pad = np.zeros(16000, np.float32)
    for name, make in modes.items():
        hit = double = total = 0
        for p in paths(args.clips):
            a = np.concatenate([pad, load(p), pad])
            n = len(fires(a, make(), args.speech_rms))
            total += 1
            hit += n == 1
            double += n > 1
        if total:
            print(f"{name:8s} speech clips with exactly one fire: {hit}/{total}, fired more than once: {double}")
        for p in paths(args.room):
            a = load(p)
            f = fires(a, make(), args.speech_rms)
            minutes = len(a) / 16000 / 60
            print(f"{name:8s} {p.name}: {len(f)} fires in {minutes:.1f} min ({len(f) / minutes:.1f}/min)")


if __name__ == "__main__":
    sys.exit(main())
