import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

PROFILES_DIR = Path(__file__).resolve().parents[2] / "resona_base" / "profiles"


def gpu_used_mb() -> str:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=True,
        )
        return out.stdout.strip().splitlines()[0] + " MiB"
    except Exception:
        return "n/a"


def timed(name, fn):
    t0 = time.perf_counter()
    result = fn()
    print(f"{name:<18} {time.perf_counter() - t0:7.2f}s   gpu {gpu_used_mb()}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="load all four resona_base models once and time each")
    parser.add_argument("--voice", default="pritam", help="profile name under resona_base/profiles/")
    args = parser.parse_args()

    from resona_base import VoiceProfile, generate, is_turn_complete, synthesize, transcribe

    print(f"{'baseline':<18} {'':>8}   gpu {gpu_used_mb()}")
    profile = VoiceProfile.load(PROFILES_DIR / f"{args.voice}.pt")
    zeros = np.zeros(16000, dtype=np.float32)  # 1 s of 16 kHz mono silence, (16000,)
    timed("is_turn_complete", lambda: is_turn_complete(zeros, 16000))
    timed("transcribe", lambda: transcribe(zeros, 16000))
    timed("generate", lambda: list(generate([{"role": "user", "content": "hi"}])))
    timed("synthesize", lambda: list(synthesize("Hello.", profile)))


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)
