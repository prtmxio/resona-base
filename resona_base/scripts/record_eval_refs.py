import argparse
import sys
import time
from pathlib import Path

import sounddevice as sd
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))
from sentences import TEST_SENTENCES

REFS_DIR = Path("eval/refs")
SR = 16000


def _record_seconds(text: str) -> float:
    # ~0.5s/word at a relaxed pace, plus headroom so a slow read isn't clipped
    return max(4.0, 0.55 * len(text.split()) + 2.5)


def _record(seconds: float):
    for n in (3, 2, 1):
        print(f"  {n}", flush=True)
        time.sleep(1)
    print("  🎙  Go!", flush=True)
    audio = sd.rec(int(seconds * SR), samplerate=SR, channels=1, dtype="float32")
    sd.wait()
    return audio[:, 0]  # (T, 1) -> (T,)


def main() -> None:
    parser = argparse.ArgumentParser(description="Record yourself reading each eval sentence")
    parser.add_argument("name", help="voice name, e.g. pritam -- saved under eval/refs/<name>/")
    args = parser.parse_args()

    out_dir = REFS_DIR / args.name
    out_dir.mkdir(parents=True, exist_ok=True)

    items = [
        (category, i, text)
        for category, (_language, sentences) in TEST_SENTENCES.items()
        for i, text in enumerate(sentences)
    ]
    for n, (category, i, text) in enumerate(items, 1):
        seconds = _record_seconds(text)
        while True:
            print(f"\n[{n}/{len(items)}] {category} — read this naturally ({seconds:.0f}s):\n\n    \"{text}\"\n")
            input("Press Enter when ready...")
            audio = _record(seconds)
            print("  Done.")
            if input("  Enter = keep & next, r = redo: ").strip().lower() != "r":
                break
        path = out_dir / f"{category}_{i}.wav"
        sf.write(path, audio, SR)
        print(f"  saved {path}")

    print(f"\nAll {len(items)} recordings saved to {out_dir}/")


if __name__ == "__main__":
    main()
