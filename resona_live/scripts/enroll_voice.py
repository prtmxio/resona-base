"""Enroll your voice for the optional voice check (stored locally, gitignored under data/private/).

usage: enroll_voice.py --record 12        record 12 s from the default mic, read anything out loud
       enroll_voice.py --wav a.wav b.wav  16 kHz mono clips instead
"""
import argparse
import sys
import wave

import numpy as np

from resona_live.processors.vad import FrameVad
from resona_live.processors.voiceid import VOICE_FILE, VoiceId


def load(path) -> np.ndarray:
    with wave.open(path) as w:
        if w.getframerate() != 16000 or w.getnchannels() != 1:
            raise SystemExit(f"{path}: need 16 kHz mono")
        return np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768  # (n,)


def voiced(audio: np.ndarray) -> np.ndarray:
    vad, keep = FrameVad(), []
    for i in range(0, len(audio) - 399, 400):
        block = audio[i : i + 400]
        vad.push(block)
        if vad.prob >= 0.5:
            keep.append(block)
    return np.concatenate(keep) if keep else np.zeros(0, np.float32)


def record(seconds: float) -> np.ndarray:
    import sounddevice as sd

    print(f"recording {seconds:.0f} s: read anything out loud at your normal volume...", flush=True)
    rec = sd.rec(int(seconds * 16000), samplerate=16000, channels=1, dtype="float32")
    sd.wait()
    return rec[:, 0]  # (n, 1) -> (n,)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--record", type=float)
    ap.add_argument("--wav", nargs="*")
    args = ap.parse_args()
    if bool(args.record) == bool(args.wav):
        sys.exit("give exactly one of --record SECONDS or --wav FILES")
    clips = [record(args.record)] if args.record else [load(p) for p in args.wav]
    speech = np.concatenate([voiced(c) for c in clips])
    try:
        vid = VoiceId.enroll(speech)
    except ValueError as e:
        sys.exit(str(e))
    print(f"enrolled from {len(speech) / 16000:.1f} s of speech -> {VOICE_FILE}")
    seg = speech[: 16000]
    print(f"self-check: first second of the enrollment audio scores {vid.score(seg):.2f} (not a test, just a sanity value)")


if __name__ == "__main__":
    main()
