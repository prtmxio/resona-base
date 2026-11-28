import argparse
import shutil
from pathlib import Path

import numpy as np
import torch

from resona_base import VoiceProfile
from resona_base.tts import _get_tts

PROFILES_DIR = Path("profiles")
_CODES_PER_S = 50
_SAMPLES_PER_CODE = 480  # 24kHz decoded audio / 50 codes per second
_VOICED_RMS = 0.02
_PAD_CODES = 5  # keep 0.1s around speech so word onsets/offsets aren't clipped


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Cut leading/trailing silence off a saved profile's reference codes, in place (keeps a backup)."
    )
    parser.add_argument("name", help="profiles/<name>.pt")
    args = parser.parse_args()

    path = PROFILES_DIR / f"{args.name}.pt"
    profile = VoiceProfile.load(path)
    codes = profile.ref_codes.flatten()

    codec = _get_tts().codec
    with torch.no_grad():
        # [F] -> [1, 1, F] in, [1, 1, F*480] out -> flat 24kHz waveform
        wav = codec.decode_code(codes[None, None, :].long()).flatten().cpu().numpy()
    # one RMS per code frame: (F*480,) -> (F, 480) -> (F,)
    rms = np.sqrt((wav[: len(codes) * _SAMPLES_PER_CODE].reshape(-1, _SAMPLES_PER_CODE) ** 2).mean(axis=1))
    voiced = np.flatnonzero(rms > _VOICED_RMS)
    if len(voiced) == 0:
        raise SystemExit(f"{path}: no speech found in the reference")

    start = max(0, voiced[0] - _PAD_CODES)
    end = min(len(codes), voiced[-1] + 1 + _PAD_CODES)
    backup = PROFILES_DIR / f"{args.name}_untrimmed.pt"
    if not backup.exists():
        shutil.copy(path, backup)

    profile.ref_codes = codes[start:end].clone()
    profile.save(path)
    print(
        f"{path}: {len(codes) / _CODES_PER_S:.1f}s -> {(end - start) / _CODES_PER_S:.1f}s "
        f"(cut {start / _CODES_PER_S:.1f}s lead, {(len(codes) - end) / _CODES_PER_S:.1f}s tail); backup at {backup}"
    )


if __name__ == "__main__":
    main()
