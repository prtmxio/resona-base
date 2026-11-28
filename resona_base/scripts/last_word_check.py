import argparse
import re
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))
from sentences import TEST_SENTENCES

from resona_base import VoiceProfile, synthesize, transcribe

TTS_SR = 24000


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z']+", text.lower())


def main() -> None:
    parser = argparse.ArgumentParser(description="How often does the last word of each English test sentence survive?")
    parser.add_argument("--voice", default="pritam")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--tag", default="lastword")
    args = parser.parse_args()

    profile = VoiceProfile.load(Path("profiles") / f"{args.voice}.pt")
    out_dir = Path("eval/results/bench") / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    _language, sentences = TEST_SENTENCES["pure-EN"]

    hits = 0
    for run in range(args.runs):
        for i, text in enumerate(sentences):
            wav = np.concatenate(list(synthesize(text, profile, language="en-us")))
            path = out_dir / f"run{run}_EN_{i}.wav"
            sf.write(path, wav, TTS_SR)
            heard = transcribe(wav, TTS_SR, language="en")
            ok = _words(text)[-1] in _words(heard)
            hits += ok
            print(f"  [{'ok ' if ok else 'CUT'}] {path}  \"{heard}\"", flush=True)
    total = args.runs * len(sentences)
    print(f"\nlast word heard: {hits}/{total}   (audio in {out_dir}/)")


if __name__ == "__main__":
    main()
