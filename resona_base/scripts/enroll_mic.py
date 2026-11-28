import argparse
import time
from pathlib import Path

import sounddevice as sd

from audio_device import select_audio_device
from resona_base import enroll

PROFILES_DIR = Path("profiles")
SR = 16000

REF_TEXT = "Hi there! This is a quick recording of my voice, so the system can learn how I sound. Pretty exciting, right?"


def main() -> None:
    parser = argparse.ArgumentParser(description="Enroll a voice profile from a mic recording")
    parser.add_argument("name", help="profile name to save under profiles/ (e.g. ankit)")
    parser.add_argument("--seconds", type=float, default=12.0, help="recording length")
    parser.add_argument("--text", default=REF_TEXT, help="your own line to say -- casual, the way you talk")
    parser.add_argument("--language", default="en-us", choices=["en-us", "hi-romanized"], help="language of --text")
    args = parser.parse_args()
    select_audio_device()

    print(f'Say this the way you would to a friend, not read-aloud:\n\n  "{args.text}"\n')
    input("Press Enter when ready...")

    # Recording starts right as the countdown hits zero, not on Enter — any
    # reaction-time gap here becomes leading silence in ref_audio, and
    # enroll() trims by position from the start, so a late start can clip
    # speech off the end instead.
    for n in (3, 2, 1):
        print(n, flush=True)
        time.sleep(1)
    print("Go!", flush=True)

    audio = sd.rec(int(args.seconds * SR), samplerate=SR, channels=1, dtype="float32")
    sd.wait()
    print("Done recording.")

    profile = enroll(audio[:, 0], args.text, ref_language=args.language)  # (T, 1) -> (T,)
    profile.name = args.name
    profile.save(PROFILES_DIR / f"{args.name}.pt")
    print(f"Saved profile to {PROFILES_DIR / f'{args.name}.pt'}")


if __name__ == "__main__":
    main()
