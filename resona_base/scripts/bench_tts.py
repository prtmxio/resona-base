import argparse
import difflib
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))
from sentences import TEST_SENTENCES
from synth_wer import synth_wer

from resona_base import VoiceProfile, synthesize, transcribe
from resona_base.tts import NUMBER_WORDS, _get_tts, _phoneme_count, _phonemizer_for, words

TTS_SR = 24000
BENCH_DIR = Path("eval/results/bench")
# Whole-clip phonemes/s on clips judged complete by ear ran 4.8-13.1;
# clips that cut off mid-sentence ran 16-19.
_CUT_RATE = 14.0
_RUNAWAY_RATE = 4.0
_EN_MISS_WER = 0.25
_HI_MISS_COVERAGE = 2 / 3
_hinglish = None


def _english_words_heard(text: str, hypothesis: str) -> float | None:
    global _hinglish
    if _hinglish is None:
        from resona_base.phonemize_hi import HinglishPhonemizer

        _hinglish = HinglishPhonemizer()
    targets = [core.lower() for lang, core, _ in _hinglish.routes(text) if lang == "en" and core]
    if not targets:
        return None
    heard = words(hypothesis)
    return sum(any(difflib.SequenceMatcher(None, t, h).ratio() >= 0.7 for h in heard) for t in targets) / len(targets)


def _repeats(hypothesis: str) -> bool:
    tokens = [t for t in re.split(r"[\s\-]+", re.sub(r"[^\w\s\-]", "", hypothesis.lower())) if t]
    return any(tokens[i] == tokens[i + 1] == tokens[i + 2] for i in range(len(tokens) - 2))


def _flags(category: str, text: str, hypothesis: str, seconds: float, rate: float) -> list[str]:
    flags = []
    if not hypothesis.strip() or seconds < 0.5:
        flags.append("EMPTY")
    if rate > _CUT_RATE:
        flags.append("CUT")
    if rate < _RUNAWAY_RATE:
        flags.append("RUNAWAY")
    if _repeats(hypothesis):
        flags.append("REPEAT")
    # Whisper can't spell Hinglish (human recordings score ~0.7), so the
    # transcript-error flag is English-only.
    # number words are dropped from the text and digits from the transcript:
    # Whisper writes "seven thirty" as "7.30", which isn't a missing word
    if category == "pure-EN" and synth_wer(
        " ".join(w for w in words(text) if w not in NUMBER_WORDS), " ".join(words(hypothesis))
    ) > _EN_MISS_WER:
        flags.append("EN_MISS")
    # Hindi words can't be judged from Whisper's spelling, but the English
    # words inside a Hinglish sentence can -- a clip cut off before "free"
    # in "...phir free hoon" loses it.
    if category == "code-mixed":
        heard = _english_words_heard(text, hypothesis)
        if heard is not None and heard < _HI_MISS_COVERAGE:
            flags.append("HI_MISS")
    return flags


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-run TTS failure benchmark over the eval sentences.")
    parser.add_argument("--tag", required=True)
    parser.add_argument("--voice", default="pritam")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--rescore", action="store_true", help="recompute flags for an existing <tag>.json, no synthesis")
    args = parser.parse_args()

    if args.rescore:
        rows = json.loads((BENCH_DIR / f"{args.tag}.json").read_text())
        for r in rows:
            text = TEST_SENTENCES[r["category"]][1][r["i"]]
            r["flags"] = _flags(r["category"], text, r["hypothesis"], r["seconds"], r["rate"])
        _report(args.tag, args.runs, rows)
        return

    profile = VoiceProfile.load(Path("profiles") / f"{args.voice}.pt")
    audio_dir = BENCH_DIR / args.tag
    audio_dir.mkdir(parents=True, exist_ok=True)
    tts = _get_tts()

    rows = []
    for run in range(args.runs):
        for category, (language, sentences) in TEST_SENTENCES.items():
            phonemizer = _phonemizer_for(language, tts)
            for i, text in enumerate(sentences):
                start = time.perf_counter()
                try:
                    wav = np.concatenate(list(synthesize(text, profile, language=language)))
                except ValueError:
                    wav = np.zeros(TTS_SR // 10, dtype=np.float32)
                synth_s = time.perf_counter() - start
                path = audio_dir / f"run{run}_{category}_{i}.wav"
                sf.write(path, wav, TTS_SR)
                seconds = len(wav) / TTS_SR
                rate = _phoneme_count(phonemizer.phonemize([text])[0]) / max(seconds, 1e-3)
                hypothesis = transcribe(wav, TTS_SR, language="en")
                flags = _flags(category, text, hypothesis, seconds, rate)
                rows.append(
                    {"run": run, "category": category, "i": i, "seconds": seconds, "rate": rate, "synth_s": synth_s,
                     "hypothesis": hypothesis, "flags": flags, "path": str(path)}
                )
                mark = " ".join(flags) or "ok"
                print(
                    f"  run{run} {category}_{i} {seconds:5.1f}s {rate:5.1f}ph/s took {synth_s:4.1f}s [{mark}] \"{hypothesis}\"",
                    flush=True,
                )
    (BENCH_DIR / f"{args.tag}.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False))
    _report(args.tag, args.runs, rows)


def _report(tag: str, runs: int, rows: list[dict]) -> None:
    print(f"\n== {tag}: {runs} runs x {sum(len(s) for _, s in TEST_SENTENCES.values())} sentences ==")
    for category, (_language, sentences) in TEST_SENTENCES.items():
        cat_rows = [r for r in rows if r["category"] == category]
        flagged = [r for r in cat_rows if r["flags"]]
        counts = Counter(f for r in cat_rows for f in r["flags"])
        print(f"{category}: {len(flagged)}/{len(cat_rows)} clips flagged {dict(counts)}")
        times = [r["synth_s"] for r in cat_rows if "synth_s" in r]
        if times:
            print(f"  synth time per sentence: avg {sum(times) / len(times):.1f}s, worst {max(times):.1f}s")
        for i in range(len(sentences)):
            n = sum(1 for r in cat_rows if r["i"] == i and r["flags"])
            print(f"  {category}_{i}: {n}/{runs} flagged")
    print("\nflagged clips (listen to these):")
    for r in rows:
        if r["flags"]:
            print(f"  {r['path']}  {' '.join(r['flags'])}")



if __name__ == "__main__":
    main()
