import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))
from sentences import TEST_SENTENCES
from wordfreq import zipf_frequency

from resona_base.phonemize_hi import (
    _EN_FREQ_THRESHOLD,
    _LEXICON_TRUST_COUNT,
    _LEXICON_TRUST_MAX_ZIPF,
    _ROMAN_TO_DEVANAGARI,
    HinglishPhonemizer,
    _split,
    roman_key,
)


def source(ph: HinglishPhonemizer, word: str) -> str:
    lower = word.lower()
    if lower.isdigit():
        return "digit"
    if lower in _ROMAN_TO_DEVANAGARI:
        return "table"
    hit = ph._lexicon.get(roman_key(lower))
    zipf = zipf_frequency(lower, "en")
    if hit and hit[1] >= _LEXICON_TRUST_COUNT and zipf < _LEXICON_TRUST_MAX_ZIPF:
        return "lexicon"
    if zipf >= _EN_FREQ_THRESHOLD:
        return "english"
    if hit:
        return "lexicon-weak"
    return "rules"


def main() -> None:
    parser = argparse.ArgumentParser(description="List words that reach the weakest phonemizer stages.")
    parser.add_argument("file", nargs="?", type=Path, help="text file, one sentence per line (default: eval sentences)")
    args = parser.parse_args()
    if args.file:
        sentences = [s.strip() for s in args.file.read_text(encoding="utf-8").splitlines() if s.strip()]
    else:
        sentences = [s for _lang, ss in TEST_SENTENCES.values() for s in ss]

    ph = HinglishPhonemizer()
    seen: dict[str, Counter] = {}
    for sentence in sentences:
        for raw in sentence.split():
            _lead, core, _trail = _split(raw)
            if core:
                seen.setdefault(source(ph, core), Counter())[core.lower()] += 1

    for kind in ("rules", "lexicon-weak", "digit"):
        words = seen.get(kind, Counter())
        print(f"\n{kind} ({len(words)} words)")
        for word, n in sorted(words.items()):
            if kind == "rules":
                guess = ph.route(word)[1]
            elif kind == "lexicon-weak":
                hit = ph._lexicon[roman_key(word)]
                guess = f"{hit[0]} (corpus count {hit[1]})"
            else:
                guess = ""
            print(f"  {word:<16} x{n}  {guess}")
    total = sum(sum(c.values()) for c in seen.values())
    print(f"\ntotal words {total}: " + ", ".join(f"{k} {sum(v.values())}" for k, v in sorted(seen.items())))


if __name__ == "__main__":
    main()
