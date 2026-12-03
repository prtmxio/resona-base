import argparse
import json
import math
import os
import signal
import sys
from pathlib import Path

import numpy as np
from run_l1 import RESULTS_DIR
from run_leak import synthetic_reply
from scipy.signal import resample_poly

from resona_live.aec import AecError, AecSession
from resona_live.app import ROOT, _guarded, refuse_if_busy
from resona_live.audio import select_audio_device
from resona_live.frames import MIC_SR
from resona_live.processors.turn import rms

NOISE_S = 1.5
SECONDS = 10
OUT = "aec_check.json"
FAKE = {"g": 0.3, "delay_s": 0.05, "sigma": 0.003, "cold_db": 18, "warm_db": 30, "adapt_s": 3}


def load_reply(path: Path | None, seconds: float, fake: bool) -> np.ndarray:
    path = path or ROOT / "data" / "leak" / "reply.npy"
    if not fake and not path.exists():
        sys.exit(f"{path} not found; render it first with scripts/run_leak.py or run_l2.py --calibrate-echo")
    reply = synthetic_reply(seconds) if fake else np.load(path).astype(np.float32)
    return resample_poly(reply, 2, 3).astype(np.float32)[: int(seconds * MIC_SR)]  # (N,) at 24 kHz -> (2N/3,) at 16 kHz


def record_real(play: np.ndarray, device, warmup_s: float) -> tuple[np.ndarray, np.ndarray]:
    import sounddevice as sd

    noise = sd.rec(int(NOISE_S * MIC_SR), samplerate=MIC_SR, channels=1, dtype="float32", device=device)
    sd.wait()
    # playrec starts output and input in one stream; a separate sd.play then sd.rec would stop the first
    if warmup_s:
        sd.playrec(play[: int(warmup_s * MIC_SR)].reshape(-1, 1), samplerate=MIC_SR, channels=1, dtype="float32", device=device)  # (N,) -> (N, 1)
        sd.wait()
    rec = sd.playrec(play.reshape(-1, 1), samplerate=MIC_SR, channels=1, dtype="float32", device=device)  # (N,) -> (N, 1)
    sd.wait()
    return noise[:, 0], rec[:, 0]  # (N, 1) -> (N,)


def record_fake(play: np.ndarray, aec: bool, warmup_s: float) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    noise = FAKE["sigma"] * rng.standard_normal(int(NOISE_S * MIC_SR))
    leak = FAKE["g"] * np.concatenate([np.zeros(int(FAKE["delay_s"] * MIC_SR)), play])[: len(play)]
    if aec:
        t = warmup_s + np.arange(len(play)) / MIC_SR
        db = np.where(t < FAKE["adapt_s"], FAKE["cold_db"], FAKE["warm_db"])
        leak = leak * 10 ** (-db / 20)
    return noise.astype(np.float32), (leak + FAKE["sigma"] * rng.standard_normal(len(play))).astype(np.float32)


def per_second(x: np.ndarray, floor: float) -> list[dict]:
    rows = []
    for i in range(len(x) // MIC_SR):
        level = rms(x[i * MIC_SR : (i + 1) * MIC_SR])
        rows.append({"s": i, "rms": level, "db_vs_floor": 20 * math.log10(max(level, 1e-12) / floor)})
    return rows


def run(args, session) -> int:
    play = load_reply(args.reply, args.seconds, args.fake)
    if args.fake:
        noise, rec = record_fake(play, args.aec, args.warmup)
    else:
        refuse_if_busy()
        if session:
            try:
                print(f"aec: on ({session.start()})", flush=True)
            except AecError as e:
                sys.exit(f"aec failed: {e}")
        print(f"playing {len(play) / MIC_SR:.0f} s at the current system volume, stay silent ({NOISE_S} s of silence first)", flush=True)
        noise, rec = record_real(play, select_audio_device(), args.warmup)
    floor = max(rms(noise), 1e-9)
    out_rows, mic_rows = per_second(play, 1.0), per_second(rec, floor)
    print(f"noise floor rms {floor:.5f}\n  s  out_rms  mic_rms  dB vs floor")
    for o, m in zip(out_rows, mic_rows):
        print(f"{m['s']:3d}  {o['rms']:7.4f}  {m['rms']:7.5f}  {m['db_vs_floor']:+8.1f}")
    result = {"warmup_s": args.warmup, "floor_rms": floor, "out_rms_per_s": [o["rms"] for o in out_rows], "mic_per_s": mic_rows,
              "mean_db_vs_floor": float(np.mean([m["db_vs_floor"] for m in mic_rows]))}
    out = args.out if args.out.is_absolute() else RESULTS_DIR / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    merged = json.loads(out.read_text()) if out.exists() else {}
    merged["aec" if args.aec else "raw"] = result
    out.write_text(json.dumps(merged, indent=2))
    print(f"wrote {out}")
    return 0


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Measure how much of a played reply reaches the mic, raw or with module-echo-cancel")
    parser.add_argument("--aec", action="store_true", help="load module-echo-cancel for the measurement and restore everything afterwards")
    parser.add_argument("--warmup", type=float, default=0.0, help="seconds of the reply played first to let the canceller adapt")
    parser.add_argument("--seconds", type=float, default=SECONDS)
    parser.add_argument("--reply", type=Path, help="24 kHz float32 .npy (default data/leak/reply.npy)")
    parser.add_argument("--out", type=Path, default=Path(OUT), help="json path; relative paths are under eval/results/")
    parser.add_argument("--fake", action="store_true", help="synthetic recording, no device, no pactl")
    args = parser.parse_args(argv)
    session = AecSession() if args.aec and not args.fake else None
    if session:
        signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(143))
    code = 1
    try:
        code = _guarded(lambda: run(args, session))
    finally:
        if session:
            session.stop()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)


if __name__ == "__main__":
    main()
