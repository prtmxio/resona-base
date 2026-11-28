import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))
from sentences import TEST_SENTENCES

from resona_base.phonemize_hi import HinglishPhonemizer


def main() -> None:
    ph = HinglishPhonemizer()
    _language, sentences = TEST_SENTENCES["code-mixed"]
    for i, sentence in enumerate(sentences):
        print(f"\n[code-mixed_{i}] {sentence}")
        for lang, core, trail in ph.routes(sentence):
            phones = ph._wp.word(lang, core) if core else ""
            print(f"  {lang}  {core + trail:<14} {phones}")


if __name__ == "__main__":
    main()
