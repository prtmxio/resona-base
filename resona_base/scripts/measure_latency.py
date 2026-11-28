import argparse
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from resona_base import VoiceProfile, generate, is_turn_complete, synthesize, transcribe
from resona_base.llm import _get_llm
from resona_base.tts import _get_tts
from resona_base.turn import _get_smart_turn, _get_vad
from resona_base.asr import _get_asr
from resona_base.util import to_mono_16k

PROFILES_DIR = Path("profiles")
REFS_DIR = Path("eval/refs/pritam")
SR = 16000
TTS_SR = 24000
TRAILING_SILENCE_S = 0.8
POLL_INTERVAL_S = 0.5


def _ms(start: float) -> float:
    return (time.perf_counter() - start) * 1000


def _load_models() -> dict[str, float]:
    loads = {}
    for name, fn in (("vad+turn", lambda: (_get_vad(), _get_smart_turn())), ("asr", _get_asr), ("llm", _get_llm), ("tts", _get_tts)):
        t = time.perf_counter()
        fn()
        loads[name] = _ms(t)
    return loads


def _turn(clip: str, language: str, profile: VoiceProfile, messages: list[dict]) -> dict:
    audio, sr = sf.read(REFS_DIR / f"{clip}.wav", dtype="float32")
    speech = to_mono_16k(audio, sr)
    buffer = np.concatenate([speech, np.zeros(int(TRAILING_SILENCE_S * SR), dtype=np.float32)])

    t = time.perf_counter()
    complete = is_turn_complete(buffer, SR)
    turn_ms = _ms(t)

    t = time.perf_counter()
    text = transcribe(speech, SR)
    asr_ms = _ms(t)

    row = {"clip": clip, "speech_s": len(speech) / SR, "turn_complete": complete, "turn_ms": turn_ms, "asr_ms": asr_ms, "heard": text}
    turn_messages = [*messages, {"role": "user", "content": text}]

    t = time.perf_counter()
    reply = generate(turn_messages)
    first = next(reply, None)
    row["llm_first_ms"] = _ms(t)
    row["first_sentence"] = first or ""
    if not first:
        return row

    t = time.perf_counter()
    try:
        chunk = next(synthesize(first, profile, language=language))
        row["tts_first_ms"] = _ms(t)
        row["tts_audio_s"] = len(chunk) / TTS_SR
    except (ValueError, StopIteration):
        row["tts_first_ms"] = _ms(t)
        row["tts_audio_s"] = 0.0
    for _ in reply:
        pass
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description="Per-stage latency of mic-end -> first audio, on recorded speech")
    parser.add_argument("--voice", default="pritam")
    parser.add_argument("--clips", nargs="+", default=["pure-EN_0", "pure-EN_1", "pure-EN_2", "pure-EN_3", "pure-EN_4"])
    parser.add_argument("--language", default="en-us", choices=["en-us", "hi-romanized"])
    parser.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args()

    profile = VoiceProfile.load(PROFILES_DIR / f"{args.voice}.pt")
    print("loading models...")
    loads = _load_models()
    print("  " + ", ".join(f"{k} {v / 1000:.1f}s" for k, v in loads.items()))

    print("warm-up turn (not counted)...")
    _turn(args.clips[0], args.language, profile, [])

    rows = []
    for rep in range(args.repeats):
        for clip in args.clips:
            row = _turn(clip, args.language, profile, [])
            row["wait_ms"] = TRAILING_SILENCE_S * 1000 + POLL_INTERVAL_S * 1000 / 2
            row["total_ms"] = row["wait_ms"] + row["turn_ms"] + row["asr_ms"] + row["llm_first_ms"] + row.get("tts_first_ms", 0.0)
            rows.append(row)
            print(
                f"  r{rep} {clip:<12} turn {row['turn_ms']:5.0f}  asr {row['asr_ms']:5.0f}  "
                f"llm1 {row['llm_first_ms']:5.0f}  tts1 {row.get('tts_first_ms', 0):5.0f}  "
                f"=> {row['total_ms'] / 1000:4.1f}s  complete={row['turn_complete']}  heard=\"{row['heard'][:40]}\""
            )

    print(f"\nmedian over {len(rows)} turns, ms from end of speech to first audio")
    stages = [("end-of-turn wait (0.8s silence + poll avg)", "wait_ms"), ("turn check", "turn_ms"), ("ASR", "asr_ms"), ("LLM first sentence", "llm_first_ms"), ("TTS first sentence", "tts_first_ms"), ("TOTAL", "total_ms")]
    for label, key in stages:
        values = [r[key] for r in rows if key in r]
        print(f"  {label:<44} {statistics.median(values):7.0f}   (min {min(values):.0f}, max {max(values):.0f})")
    audio = [r["tts_audio_s"] for r in rows if r.get("tts_audio_s")]
    gen = [r["tts_first_ms"] / 1000 for r in rows if r.get("tts_audio_s")]
    if audio:
        print(f"\nfirst sentence: median {statistics.median(audio):.1f}s of audio took {statistics.median(gen):.1f}s to generate")


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    # skip interpreter teardown: unloading the llama.cpp and torch models can hang for minutes
    os._exit(0)
