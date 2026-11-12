import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from indic_transliteration import sanscript
from transformers import AutoTokenizer
from wordfreq import zipf_frequency

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_corpus import index_indictts_hindi, index_slr104

from resona_base.phonemize_hi import (
    _LEXICON_PATH,
    _WordPhonemizer,
    devanagari_key,
    phonemize_routes,
    script_routes,
)
from resona_base.romanize_hi import romanize_mixed

_TOKENIZER_REPO = "Qwen/Qwen2.5-0.5B"
_FIXED_TEMPLATE_OVERHEAD = 14
_TOKEN_BUDGET = 2048

# The phonemizer v1/v2 were built with, kept verbatim so each v2 row's IPA
# can be matched back to the raw transcript it came from (the parquet keeps
# only IPA and codes).
_OLD_EN_FREQ_THRESHOLD = 2.5
_OLD_HINDI_OVERRIDE = {
    "hai", "hain", "ho", "hu", "hoon", "tha", "thi", "the",
    "kal", "aaj", "abhi", "kab", "kyun", "kyu", "kaise", "kahan", "kya",
    "nahi", "nai", "haan", "ha", "to", "toh", "bhi", "hi", "tak",
    "mein", "me", "se", "ko", "ka", "ki", "ke", "wala", "wali",
    "main", "mujhe", "tum", "tumko", "hum", "humko", "woh", "yeh", "ye",
    "chalo", "chal", "gya", "gayi", "krna", "krdunga", "krdoonga",
    "krlete", "krlo", "karo", "kar", "karna", "dekhte", "milte", "bje",
    "robu", "jaana", "jana", "kaam", "usa",
}


def _old_route(word: str) -> tuple[str, str]:
    bare = word.strip(",.?!").lower()
    if bare in _OLD_HINDI_OVERRIDE or bare.isdigit():
        is_hi = True
    else:
        is_hi = zipf_frequency(bare, "en") < _OLD_EN_FREQ_THRESHOLD
    if is_hi:
        return "hi", sanscript.transliterate(word, sanscript.ITRANS, sanscript.DEVANAGARI)
    return "en", word


def _old_ipa(wp: _WordPhonemizer, raw: str) -> str:
    return " ".join(wp.word(*_old_route(w)) for w in romanize_mixed(raw).split())


def main() -> None:
    # Old pipeline phonemized with punctuation preserved; the new one strips
    # it per word, so the old one gets its own backends.
    from phonemizer.backend import EspeakBackend

    old_kwargs = dict(preserve_punctuation=True, with_stress=True, words_mismatch="ignore", language_switch="remove-flags")
    old_wp = _WordPhonemizer()
    old_wp._backends = {"hi": EspeakBackend(language="hi", **old_kwargs), "en": EspeakBackend(language="en-us", **old_kwargs)}
    new_wp = _WordPhonemizer()

    utts = index_indictts_hindi(Path("data/raw/indictts_hindi"), None) + index_slr104(Path("data/raw/slr104"), None)
    raws = sorted({u.raw_text for u in utts})
    print(f"{len(raws)} unique Hindi/SLR104 transcripts")

    old_wp.prefetch({_old_route(w) for r in raws for w in romanize_mixed(r).split()})
    old_to_raw = defaultdict(set)
    for r in raws:
        old_to_raw[_old_ipa(old_wp, r)].add(r)

    new_wp.prefetch({(lang, core) for r in raws for lang, core, _ in script_routes(r)})
    new_ipa = {r: phonemize_routes(new_wp, script_routes(r)) for r in raws}

    lexicon_counts: dict[str, Counter] = defaultdict(Counter)
    for u in utts:
        for lang, core, _ in script_routes(u.raw_text):
            if lang == "hi":
                lexicon_counts[devanagari_key(core)][core] += 1
    lexicon = {}
    for key, words in lexicon_counts.items():
        word, _ = words.most_common(1)[0]
        total = sum(words.values())
        if key and total >= 2:
            lexicon[key] = [word, total]
    _LEXICON_PATH.write_text(json.dumps(lexicon, ensure_ascii=False), encoding="utf-8")
    print(f"lexicon: {len(lexicon)} spelling keys -> {_LEXICON_PATH}")

    tokenizer = AutoTokenizer.from_pretrained(_TOKENIZER_REPO)

    def n_tok(s: str) -> int:
        return len(tokenizer.encode(s, add_special_tokens=False))

    for src, dst in [
        (Path("data/processed/train_v2.parquet"), Path("data/processed/train_v3.parquet")),
        (Path("data/held_out/codemixed_eval_v2.parquet"), Path("data/held_out/codemixed_eval_v3.parquet")),
    ]:
        rows = pq.read_table(src).to_pylist()
        out, unmatched, ambiguous, over_budget = [], 0, 0, 0
        for r in rows:
            if r["source"] != "english":
                fields = {}
                for col in ("text", "ref_text"):
                    candidates = old_to_raw.get(r[col], set())
                    if not candidates:
                        break
                    targets = {new_ipa[c] for c in candidates}
                    if len(targets) > 1:
                        # two transcripts collapsed to one old IPA string;
                        # can't tell which this clip says, so drop it
                        break
                    fields[col] = targets.pop()
                if len(fields) < 2:
                    if r[col] in old_to_raw:
                        ambiguous += 1
                    else:
                        unmatched += 1
                    continue
                r = {**r, **fields}
            total = _FIXED_TEMPLATE_OVERHEAD + n_tok(r["ref_text"]) + n_tok(r["text"]) + len(r["ref_codes"]) + len(r["codes"])
            if total > _TOKEN_BUDGET:
                over_budget += 1
                continue
            out.append(r)
        dst.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.table({k: [r[k] for r in out] for k in out[0]}), dst)
        print(
            f"{src.name}: {len(rows)} rows -> {len(out)} in {dst} "
            f"(unmatched {unmatched}, ambiguous {ambiguous}, over budget {over_budget})"
        )


if __name__ == "__main__":
    main()
