import json
import re
from pathlib import Path

from indic_transliteration import sanscript
from phonemizer.backend import EspeakBackend
from wordfreq import zipf_frequency

_ESPEAK_KWARGS = dict(
    preserve_punctuation=False,
    with_stress=True,
    words_mismatch="ignore",
    language_switch="remove-flags",
)

_DEVANAGARI = re.compile(r"[ऀ-ॿ]")
# Devanagari vowel signs (े, ै, ा) are combining marks, which \w doesn't
# match -- so word edges are defined as "not a letter in either script".
_WORD = re.compile(r"^([^\wऀ-ॿ]*)(.*?)([^\wऀ-ॿ]*)$")
_LEXICON_PATH = Path(__file__).with_name("hinglish_lexicon.json")

_EN_FREQ_THRESHOLD = 2.5
# A corpus Hindi word this common beats a mid-frequency English collision
# ("pe", "sa", "lo" are all real if rare English tokens).
_LEXICON_TRUST_COUNT = 30
_LEXICON_TRUST_MAX_ZIPF = 3.5

# Casual spellings the corpus lexicon can't resolve on its own: words whose
# consonant skeleton collides with a more frequent word (hai/hi both key to
# "hi"), texting contractions spanning two words (krdunga), and function
# words that are also common English (to, me, main, the).
_ROMAN_TO_DEVANAGARI = {
    "hai": "है", "hain": "हैं", "ho": "हो", "hu": "हूँ", "hoon": "हूँ", "hun": "हूँ",
    "hi": "ही", "bhi": "भी", "to": "तो", "toh": "तो", "na": "ना", "nahi": "नहीं",
    "nhi": "नहीं", "nai": "नहीं", "main": "मैं", "mai": "मैं", "mein": "में", "me": "में",
    "ka": "का", "ki": "की", "ke": "के", "ko": "को", "se": "से", "pe": "पे", "par": "पर",
    "aur": "और", "ya": "या", "kya": "क्या", "kyu": "क्यों", "kyun": "क्यों", "kal": "कल",
    "aaj": "आज", "abhi": "अभी", "bas": "बस", "mat": "मत", "lo": "लो", "sa": "सा",
    "si": "सी", "ye": "ये", "yeh": "ये", "wo": "वो", "woh": "वो", "tha": "था",
    "thi": "थी", "the": "थे", "yaar": "यार", "yar": "यार", "bje": "बजे", "baje": "बजे",
    "kr": "कर", "kar": "कर", "krna": "करना", "karna": "करना", "krke": "करके",
    "karke": "करके", "krdunga": "कर दूँगा", "kardunga": "कर दूँगा", "krdoonga": "कर दूँगा",
    "krdo": "कर दो", "kardo": "कर दो", "krlo": "कर लो", "karlo": "कर लो", "krle": "कर ले",
    "krlete": "कर लेते", "hoga": "होगा", "gya": "गया", "gaya": "गया", "gyi": "गई",
    "gayi": "गई", "rha": "रहा", "rhe": "रहे", "rhi": "रही", "rehna": "रहना",
    "kaise": "कैसे", "kab": "कब", "kahan": "कहाँ", "haan": "हाँ", "ha": "हाँ",
    "tum": "तुम", "hum": "हम", "mujhe": "मुझे", "tumhe": "तुम्हें",
    "jaana": "जाना", "jana": "जाना", "kaam": "काम", "chalo": "चलो", "chal": "चल",
    "chalein": "चलें", "chale": "चलें",
    "h": "है", "fir": "फिर", "phir": "फिर", "kaisi": "कैसी", "kaisa": "कैसा",
    "vo": "वो", "dedo": "दे दो", "yhi": "यही", "yahi": "यही",
    # words the transliteration rules garble (long vowels, geminates, nasal
    # clusters) or the lexicon resolves to a different word (khana/kehna,
    # udhaar/udhar, bachane/bachne)
    "acha": "अच्छा", "achha": "अच्छा", "accha": "अच्छा", "achi": "अच्छी", "achhi": "अच्छी",
    "keh": "कह", "kehna": "कहना", "kehte": "कहते", "kehta": "कहता", "kehti": "कहती",
    "khaya": "खाया", "khana": "खाना", "khaana": "खाना", "khaake": "खाके",
    "nind": "नींद", "neend": "नींद", "sabne": "सबने", "samosa": "समोसा",
    "shaadi": "शादी", "shadi": "शादी", "shukriya": "शुक्रिया", "sunao": "सुनाओ",
    "tayari": "तैयारी", "tayyari": "तैयारी", "tumhara": "तुम्हारा", "tumhari": "तुम्हारी",
    "tumhare": "तुम्हारे", "mera": "मेरा", "meri": "मेरी", "mere": "मेरे",
    "waha": "वहाँ", "wahan": "वहाँ", "vaha": "वहाँ", "vahan": "वहाँ",
    "de": "दे", "log": "लोग", "udhaar": "उधार", "udhar": "उधर", "bachane": "बचाने", "bujhkar": "बूझकर", "jaake": "जाके",
}

_HINDI_NUMBERS = (
    "शून्य एक दो तीन चार पाँच छह सात आठ नौ दस ग्यारह बारह तेरह चौदह पंद्रह सोलह सत्रह अठारह उन्नीस "
    "बीस इक्कीस बाईस तेईस चौबीस पच्चीस छब्बीस सत्ताईस अट्ठाईस उनतीस तीस इकतीस बत्तीस तैंतीस चौंतीस पैंतीस "
    "छत्तीस सैंतीस अड़तीस उनतालीस चालीस इकतालीस बयालीस तैंतालीस चौवालीस पैंतालीस छियालीस सैंतालीस अड़तालीस "
    "उनचास पचास इक्यावन बावन तिरेपन चौवन पचपन छप्पन सत्तावन अट्ठावन उनसठ साठ इकसठ बासठ तिरसठ चौंसठ पैंसठ "
    "छियासठ सड़सठ अड़सठ उनहत्तर सत्तर इकहत्तर बहत्तर तिहत्तर चौहत्तर पचहत्तर छिहत्तर सतहत्तर अठहत्तर उन्यासी "
    "अस्सी इक्यासी बयासी तिरासी चौरासी पचासी छियासी सत्तासी अट्ठासी नवासी नब्बे इक्यानवे बानवे तिरानवे "
    "चौरानवे पंचानवे छियानवे सत्तानवे अट्ठानवे निन्यानवे"
).split()
assert len(_HINDI_NUMBERS) == 100


def hindi_number(n: int) -> str:
    # 0-99 are irregular words, so they are a table; hundreds and thousands
    # compose ("पाँच सौ बीस"). Beyond 99,999 callers keep digit-by-digit.
    if n < 100:
        return _HINDI_NUMBERS[n]
    if n < 1000:
        head, rest = divmod(n, 100)
        return f"{_HINDI_NUMBERS[head]} सौ" + (f" {_HINDI_NUMBERS[rest]}" if rest else "")
    head, rest = divmod(n, 1000)
    return f"{_HINDI_NUMBERS[head]} हज़ार" + (f" {hindi_number(rest)}" if rest else "")


def roman_key(word: str) -> str:
    # Casual Hinglish spells the same word many ways (karna/krna/karana,
    # mein/men, hoon/hun). Map every spelling to one skeleton: fold long
    # vowels, drop medial "a" (schwa is the vowel texting omits most),
    # collapse doubled letters. A final "a" is kept: in texting it is the
    # long vowel (bacha = बचा), which separates it from बच.
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return ""
    for a, b in (("aa", "a"), ("ee", "i"), ("oo", "u"), ("ei", "e"), ("w", "v"), ("z", "j"), ("q", "k")):
        w = w.replace(a, b)
    if len(w) > 2:
        w = w[0] + w[1:-1].replace("a", "") + w[-1]
    return re.sub(r"(.)\1+", r"\1", w)


def devanagari_key(word: str) -> str:
    itrans = sanscript.transliterate(word, sanscript.DEVANAGARI, sanscript.ITRANS)
    # ITRANS spells the unspoken inherent vowel of a final consonant as a
    # short "a" (बच -> "bacha"); only a written long "A" (बचा) is said.
    if itrans.endswith("a") and len(itrans) > 1:
        itrans = itrans[:-1]
    # ITRANS marks nasals as M (anusvara) / .N (chandrabindu), which casual
    # spelling writes as a plain "n".
    itrans = itrans.replace("M", "n").replace(".N", "n").replace("~N", "n").replace("~n", "n")
    return roman_key(itrans)


def _rules_to_devanagari(word: str) -> str:
    # Last resort for words outside the lexicon: casual roman -> ITRANS.
    # A word-final "a" in texting is almost always long (thoda, padega).
    w = word.lower()
    w = w.replace("aa", "A").replace("ee", "I").replace("oo", "U").replace("w", "v")
    w = re.sub(r"ein$", "eM", w)
    w = re.sub(r"ain$", "aiM", w)
    w = re.sub(r"a$", "A", w)
    return sanscript.transliterate(w, sanscript.ITRANS, sanscript.DEVANAGARI)


class _WordPhonemizer:
    """Per-word espeak with a cache; Devanagari -> hi, Latin -> en-us.

    Used by both the corpus builder and inference so the phonemes a word
    gets in training are exactly the phonemes it gets at synthesis time.
    """

    def __init__(self):
        self._backends = {
            "hi": EspeakBackend(language="hi", **_ESPEAK_KWARGS),
            "en": EspeakBackend(language="en-us", **_ESPEAK_KWARGS),
        }
        self._cache: dict[tuple[str, str], str] = {}

    def prefetch(self, words: set[tuple[str, str]]) -> None:
        missing = sorted(w for w in words if w not in self._cache and w[1])
        for lang in ("hi", "en"):
            batch = [core for l, core in missing if l == lang]
            if batch:
                for core, phones in zip(batch, self._backends[lang].phonemize(batch)):
                    self._cache[(lang, core)] = phones.strip()

    def word(self, lang: str, core: str) -> str:
        if (lang, core) not in self._cache:
            self._cache[(lang, core)] = self._backends[lang].phonemize([core])[0].strip()
        return self._cache[(lang, core)]


def _split(word: str) -> tuple[str, str, str]:
    lead, core, trail = _WORD.match(word).groups()
    return lead, core, trail.replace("।", ".")


def _join(parts: list[str]) -> str:
    return re.sub(r"\s+", " ", " ".join(p for p in parts if p)).strip()


def script_routes(text: str) -> list[tuple[str, str, str]]:
    """Mixed-script text (Devanagari Hindi, Latin English) -> (lang, core, trailing punct) per word."""
    out = []
    for word in text.split():
        _lead, core, trail = _split(word)
        out.append(("hi" if _DEVANAGARI.search(core) else "en", core, trail))
    return out


def phonemize_routes(wp: _WordPhonemizer, routes: list[tuple[str, str, str]]) -> str:
    return _join([wp.word(lang, core) + trail if core else trail for lang, core, trail in routes])


class HinglishPhonemizer:
    """Romanized Hinglish -> phonemes, matching how the v3 corpus was phonemized.

    The corpus keeps Hindi in Devanagari, which espeak's hi voice reads
    correctly. Typed Hinglish is Latin, so each Hindi word is first mapped
    back to Devanagari: a hand table for ambiguous function words and
    texting contractions, then a lexicon of the corpus's own Devanagari
    words keyed by spelling skeleton, then transliteration rules.
    """

    def __init__(self):
        self._wp = _WordPhonemizer()
        self._lexicon: dict[str, list] = (
            json.loads(_LEXICON_PATH.read_text(encoding="utf-8")) if _LEXICON_PATH.exists() else {}
        )

    def route(self, word: str) -> tuple[str, str]:
        lower = word.lower()
        if lower.isdigit():
            if int(lower) < 100_000 and not lower.startswith("0") or lower == "0":
                return "hi", hindi_number(int(lower))
            return "hi", sanscript.transliterate(lower, sanscript.ITRANS, sanscript.DEVANAGARI)
        if lower in _ROMAN_TO_DEVANAGARI:
            return "hi", _ROMAN_TO_DEVANAGARI[lower]
        hit = self._lexicon.get(roman_key(lower))
        zipf = zipf_frequency(lower, "en")
        if hit and hit[1] >= _LEXICON_TRUST_COUNT and zipf < _LEXICON_TRUST_MAX_ZIPF:
            return "hi", hit[0]
        if zipf >= _EN_FREQ_THRESHOLD:
            return "en", word
        if hit:
            return "hi", hit[0]
        return "hi", _rules_to_devanagari(lower)

    def routes(self, text: str) -> list[tuple[str, str, str]]:
        out = []
        for word in text.split():
            _lead, core, trail = _split(word)
            if not core:
                out.append(("en", "", trail))
                continue
            lang, mapped = self.route(core)
            # a contraction like "krdunga" maps to two Devanagari words
            parts = mapped.split()
            out.extend((lang, p, "") for p in parts[:-1])
            out.append((lang, parts[-1], trail))
        return out

    def phonemize(self, text: str | list[str]) -> str | list[str]:
        single_input = isinstance(text, str)
        texts = [text] if single_input else text
        out = [phonemize_routes(self._wp, self.routes(t)) for t in texts]
        return out[0] if single_input else out
