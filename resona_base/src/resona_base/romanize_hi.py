import re

from indic_transliteration import sanscript

_DEVANAGARI_RE = re.compile(r"[ऀ-ॿ]")


def _has_devanagari(word: str) -> bool:
    return _DEVANAGARI_RE.search(word) is not None


def romanize_mixed(text: str) -> str:
    """Devanagari->Latin for Hindi spans, English words left untouched.

    Source transcripts mix Devanagari Hindi with inline Latin-script English
    words (e.g. "...bash में nested..."). Whole-sentence transliteration
    would also mangle those English words, so each word is checked for
    Devanagari codepoints individually; only matching words go through
    ITRANS. ITRANS is the same bridge scheme phonemize_hi.py transliterates
    *back* through (Latin->Devanagari) before phonemizing, so round-tripping
    through our own pipeline stays consistent even though ITRANS's casing/
    apostrophe conventions don't exactly match casual texting spelling.
    """
    words = []
    for word in text.split():
        if _has_devanagari(word):
            words.append(sanscript.transliterate(word, sanscript.DEVANAGARI, sanscript.ITRANS).lower())
        else:
            words.append(word)
    return " ".join(words)
