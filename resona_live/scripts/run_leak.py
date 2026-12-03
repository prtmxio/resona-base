import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

import numpy as np
from run_l1 import RESULTS_DIR, PROFILES_DIR, load_clips
from scipy.signal import resample_poly

from resona_live.app import ROOT, _guarded, refuse_if_busy
from resona_live.frames import MIC_SR, TTS_SR
from resona_live.processors.mic import ECHO_WINDOW_S, FRAME, MicSource
from resona_live.processors.speaker import BLOCK, OutputLevel
from resona_live.processors.tts import load_profile
from resona_live.processors.turn import rms

GAINS = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0)
DELAYS_MS = (20, 50, 80, 120)
SIGMAS = (0.0, 0.003)
FAKE_SWEEP = {"gains": (0.1, 0.5), "delays": (50,), "sigmas": (0.0,)}
CONFIGS = {"off": None, "on": {"echo_k": 1.0}, "on+2+4": {"echo_k": 1.0, "speaking_min_frames": 20, "smooth": True},
           "half_duplex": {"half_duplex": True}}
GATE_REOPEN_S = 0.15
SILENT_RMS = 1e-4
USER_S = 1.0
NOTE = ("synthetic leak model (delay+gain+white noise), 1 reply/cell; headroom is by construction; "
        "zero false fires in 'on' is partly the 10-frame rule")
TEXT = ("I think we should head to the market this afternoon, and then we can cook dinner together. "
        "That sounds like a lovely plan, so let me know when you are ready to leave.")


def synthetic_reply(seconds: float, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(int(0.18 * TTS_SR)) / TTS_SR
    env = np.sin(np.pi * t / 0.18) ** 2
    parts = []
    while sum(len(p) for p in parts) < seconds * TTS_SR:
        for _ in range(5):
            f0, amp = rng.uniform(110, 190), rng.uniform(0.15, 0.45)
            wave = sum(np.sin(2 * np.pi * f0 * h * t) / h for h in range(1, 9))
            parts.append((amp * env * wave / 2.7).astype(np.float32))
        parts.append(np.zeros(int(0.25 * TTS_SR), dtype=np.float32))
    return np.concatenate(parts)


def real_reply() -> np.ndarray:
    path = ROOT / "data" / "leak" / "reply.npy"
    if path.exists():
        return np.load(path)
    refuse_if_busy()
    from resona_base import synthesize

    profile = load_profile(PROFILES_DIR / "pritam.pt")
    audio = np.concatenate([np.asarray(a, dtype=np.float32) for a in synthesize(TEXT, profile, "en-us")])
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, audio)
    return audio


def user_clip(synthetic: bool) -> np.ndarray:
    if synthetic:
        t = np.arange(int(USER_S * MIC_SR)) / MIC_SR
        return (0.3 * np.sin(2 * np.pi * 200 * t)).astype(np.float32)
    return load_clips(["pure-EN_0"])[0][: int(2 * MIC_SR)]


def output_blocks(reply: np.ndarray) -> list[tuple[float, float, float]]:
    blocks = []
    for i in range(0, len(reply), BLOCK):
        chunk = reply[i : i + BLOCK]
        level = rms(chunk)
        if level >= SILENT_RMS:
            blocks.append((i / TTS_SR, (i + len(chunk)) / TTS_SR, level))
    return blocks


def mic_signal(reply16: np.ndarray, g: float, d_ms: int, sigma: float, seed: int,
               user: np.ndarray | None = None, t_user: float = 0.0) -> np.ndarray:
    n = len(reply16) + MIC_SR
    mic = np.zeros(n)
    d = d_ms * MIC_SR // 1000
    mic[d : d + len(reply16)] += g * reply16
    mic += sigma * np.random.default_rng(seed).standard_normal(n)
    if user is not None:
        u0 = int(t_user * MIC_SR)
        mic[u0 : u0 + len(user)] += user[: n - u0]
    return mic.astype(np.float32)


async def play(mic: np.ndarray, blocks: list, cfg: dict | None) -> tuple[list[float], list[float]]:
    play_end = blocks[-1][1]
    open_at = play_end + GATE_REOPEN_S
    gate = asyncio.Event()
    level = OutputLevel()
    src = MicSource(gate, level=None if cfg is None else level, **(cfg or {}))
    src.broadcast = lambda frame: None
    fires, rhos, cur = [], [], {"adc": 0.0}
    voiced, start = src._voiced, src._start

    def traced(block, adc):
        cur["adc"] = adc
        return voiced(block, adc)

    async def fired(interrupt):
        fires.append(cur["adc"])
        await start(interrupt)
        if cur["adc"] < open_at:
            gate.clear()
        src.listening, src.acc = False, []

    src._voiced, src._start = traced, fired
    task = asyncio.create_task(src.listen())
    bi = 0
    for k in range(len(mic) // FRAME):
        adc = k * FRAME / MIC_SR
        while bi < len(blocks) and blocks[bi][0] <= adc:
            level.add(*blocks[bi])
            bi += 1
        if adc >= open_at:
            gate.set()
        frame = mic[k * FRAME : (k + 1) * FRAME]
        if level.speaking(adc) and adc < play_end:
            ref = level.ref(adc - ECHO_WINDOW_S, adc + FRAME / MIC_SR)
            if ref > 0:
                rhos.append(rms(frame) / ref)
        src.frames.put_nowait((frame, adc))
        await asyncio.sleep(0)
    await asyncio.sleep(0)
    task.cancel()
    return fires, rhos


async def sweep(reply: np.ndarray, user: np.ndarray, onsets: tuple, gains, delays, sigmas) -> list[dict]:
    reply16 = resample_poly(reply, 2, 3).astype(np.float32)  # (N,) at 24 kHz -> (2N/3,) at 16 kHz
    blocks = output_blocks(reply)
    minutes = blocks[-1][1] / 60
    rows = []
    for g in gains:
        for d in delays:
            for sigma in sigmas:
                echo = mic_signal(reply16, g, d, sigma, seed=1)
                row = {"g": g, "d_ms": d, "sigma": sigma, "cfg": {}}
                for name, cfg in CONFIGS.items():
                    fires, rhos = await play(echo, blocks, cfg)
                    if "rho_p999" not in row:
                        p = float(np.percentile(rhos, 99.9)) if rhos else None
                        row["rho_p999"] = p
                        row["headroom_dB"] = float(-20 * np.log10(p)) if p else None
                    detects = []
                    for t_user in onsets:
                        sig = mic_signal(reply16, g, d, sigma, seed=1, user=user, t_user=t_user)
                        got, _ = await play(sig, blocks, cfg)
                        hit = next((a for a in got if a >= t_user), None)
                        detects.append(None if hit is None else (hit + FRAME / MIC_SR - t_user) * 1000)
                    hits = [x for x in detects if x is not None]
                    row["cfg"][name] = {
                        "false_per_min": len(fires) / minutes,
                        "yield": len(hits) / len(detects),
                        "detect_ms": float(np.median(hits)) if hits else None,
                    }
                rows.append(row)
    return rows


def summarize(rows: list[dict]) -> list[str]:
    lines = ["g     " + "  ".join(f"{n:>26}" for n in CONFIGS) + "   (false/min worst, yield mean, detect ms median)"]
    for g in sorted({r["g"] for r in rows}):
        cells = []
        for name in CONFIGS:
            sel = [r["cfg"][name] for r in rows if r["g"] == g]
            det = [c["detect_ms"] for c in sel if c["detect_ms"] is not None]
            cells.append(f"{max(c['false_per_min'] for c in sel):7.1f} {np.mean([c['yield'] for c in sel]):5.2f} "
                         f"{np.median(det) if det else float('nan'):8.0f}")
        lines.append(f"{g:<5} " + "  ".join(f"{c:>26}" for c in cells))
    return lines


def run(args) -> int:
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    synthetic = args.fake or args.signal == "synthetic"
    reply = synthetic_reply(3 if args.fake else 8) if synthetic else real_reply()
    user = user_clip(synthetic)
    span = len(reply) / TTS_SR
    onsets = (0.3 * span,) if args.fake else (0.25 * span, 0.5 * span, 0.75 * span)
    sweep_args = FAKE_SWEEP if args.fake else {"gains": GAINS, "delays": DELAYS_MS, "sigmas": SIGMAS}
    print(NOTE, flush=True)
    rows = asyncio.run(sweep(reply, user, onsets, **sweep_args))
    print("\n".join(summarize(rows)), flush=True)
    if args.out:
        out = args.out if args.out.is_absolute() else RESULTS_DIR / args.out
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"note": NOTE, "samples": {"replies_per_cell": 1, "user_onsets_per_cell": len(onsets)},
                                    "signal": "synthetic" if synthetic else "real", "reply_s": span, "rows": rows}, indent=2))
        print(f"wrote {out}")
    return 0


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Tier A echo-leak sweep: reply leaking into the mic vs the barge-in detector (CPU only)")
    parser.add_argument("--fake", action="store_true", help="synthetic reply, tiny sweep")
    parser.add_argument("--signal", choices=("synthetic", "real"), default="real", help="real renders one reply with synthesize (GPU)")
    parser.add_argument("--offline", action="store_true", help="force HF offline env vars")
    parser.add_argument("--out", type=Path, help="json path; relative paths are under eval/results/")
    args = parser.parse_args(argv)
    code = 1
    try:
        code = _guarded(lambda: run(args))
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)


if __name__ == "__main__":
    main()
