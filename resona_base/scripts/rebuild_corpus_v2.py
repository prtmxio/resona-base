import argparse
import random
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from transformers import AutoTokenizer

_CODEC_HZ = 50
_TOKEN_BUDGET = 2048
_FIXED_TEMPLATE_OVERHEAD = 14
_TOKENIZER_REPO = "Qwen/Qwen2.5-0.5B"
# SLR104 is cut from tutorial lectures with loose segment boundaries: 19s of
# silent typing labeled "type karein", 0.5s of audio carrying a full sentence.
# Clean IndicTTS Hindi sits at 7.7-13.6 phonemes/s (1st-99th pct), so clips
# outside 6-14 are boundary errors, not fast or slow talkers.
_MIN_RATE, _MAX_RATE = 6.0, 14.0
_ENGLISH_SPEAKERS = 2


def _phonemes(ipa: str) -> int:
    return len(re.sub(r"[ˈˌːˑ\s.,?!;:'\"\-]", "", ipa))


def _rate(clip: dict) -> float:
    return _phonemes(clip["text"]) / (len(clip["codes"]) / _CODEC_HZ)


def _clips_from(rows: list[dict]) -> list[dict]:
    # v1 paired clips cyclically within each speaker, so every clip appears
    # exactly once as a target -- the target side alone is the full clip set.
    return [
        {"text": r["text"], "codes": r["codes"], "source": r["source"], "speaker": r["speaker"]} for r in rows
    ]


def _label_english_speakers(clips: list[dict]) -> None:
    # IndicTTS English ships no speaker labels, which is why v1 fell back to
    # self-pairing (ref == target) and taught the model to repeat its
    # reference. Recover speakers from voice embeddings instead.
    from resemblyzer import VoiceEncoder, preprocess_wav
    from sklearn.cluster import KMeans

    import resona_base.tts  # noqa: F401 -- installs the torch.load patch neucodec's checkpoint needs
    from neucodec import NeuCodec

    device = "cuda" if torch.cuda.is_available() else "cpu"
    codec = NeuCodec.from_pretrained("neuphonic/neucodec").eval().to(device)
    encoder = VoiceEncoder()
    embeds = []
    with torch.no_grad():
        for i, c in enumerate(clips):
            # [F] -> [1, 1, F] in, [1, 1, F*480] out -> flat 24kHz waveform
            wav = codec.decode_code(torch.tensor(c["codes"], device=device)[None, None, :]).flatten().cpu().numpy()
            embeds.append(encoder.embed_utterance(preprocess_wav(wav, source_sr=24000)))
            if (i + 1) % 500 == 0:
                print(f"  embedded {i + 1}/{len(clips)} English clips")
    embeds = np.stack(embeds)  # (N, 256), each row L2-normalized
    labels = KMeans(n_clusters=_ENGLISH_SPEAKERS, n_init=10, random_state=0).fit_predict(embeds)
    for k in range(_ENGLISH_SPEAKERS):
        members = embeds[labels == k]
        centroid = members.mean(axis=0)
        centroid /= np.linalg.norm(centroid)
        print(f"  English speaker {k}: {len(members)} clips, mean cos to centroid {float((members @ centroid).mean()):.3f}")
    for c, k in zip(clips, labels):
        c["speaker"] = f"en_s{k}"


def _pair(clips: list[dict], ref_pool: dict[str, list[dict]], rng: random.Random, tokenizer) -> list[dict]:
    text_tokens = {}

    def n_text(c):
        key = id(c)
        if key not in text_tokens:
            text_tokens[key] = len(tokenizer.encode(c["text"], add_special_tokens=False))
        return text_tokens[key]

    by_speaker = defaultdict(list)
    for c in clips:
        by_speaker[c["speaker"]].append(c)

    records = []
    for speaker, targets in by_speaker.items():
        refs = ref_pool.get(speaker, [])
        if len(refs) < 2:
            continue
        for target in targets:
            candidates = [r for r in refs if r is not target]
            rng.shuffle(candidates)
            for ref in candidates[:5]:
                total = (
                    _FIXED_TEMPLATE_OVERHEAD + n_text(ref) + n_text(target) + len(ref["codes"]) + len(target["codes"])
                )
                if total <= _TOKEN_BUDGET:
                    records.append(
                        {
                            "ref_text": ref["text"],
                            "ref_codes": ref["codes"],
                            "text": target["text"],
                            "codes": target["codes"],
                            "source": target["source"],
                            "speaker": speaker,
                        }
                    )
                    break
    return records


def _write(records: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({k: [r[k] for r in records] for k in records[0]}), path)
    print(f"  wrote {len(records)} rows -> {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Rebuild the M6 corpus as v2: rate-filter SLR104, fix English pairing")
    parser.add_argument("--train", type=Path, default=Path("data/processed/train.parquet"))
    parser.add_argument("--held-out", type=Path, default=Path("data/held_out/codemixed_eval.parquet"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    rng = random.Random(args.seed)

    train_clips = _clips_from(pq.read_table(args.train).to_pylist())
    held_clips = _clips_from(pq.read_table(args.held_out).to_pylist())
    print(f"v1: {len(train_clips)} train clips, {len(held_clips)} held-out clips")

    def keep(c):
        return c["source"] != "slr104" or _MIN_RATE <= _rate(c) <= _MAX_RATE

    train_clips = [c for c in train_clips if keep(c)]
    held_clips = [c for c in held_clips if keep(c)]
    print(f"after rate filter [{_MIN_RATE}, {_MAX_RATE}] phonemes/s on SLR104: {len(train_clips)} train, {len(held_clips)} held-out")

    english = [c for c in train_clips if c["source"] == "english"]
    print(f"clustering {len(english)} English clips into {_ENGLISH_SPEAKERS} speakers ...")
    _label_english_speakers(english)

    tokenizer = AutoTokenizer.from_pretrained(_TOKENIZER_REPO)
    train_pool = defaultdict(list)
    for c in train_clips:
        train_pool[c["speaker"]].append(c)
    train = _pair(train_clips, train_pool, rng, tokenizer)
    # Held-out targets stay unseen; their references may come from that
    # speaker's training clips, since the reference is conditioning, not scored.
    held_pool = defaultdict(list, {k: list(v) for k, v in train_pool.items()})
    for c in held_clips:
        held_pool[c["speaker"]].append(c)
    held = _pair(held_clips, held_pool, rng, tokenizer)

    counts = defaultdict(int)
    for r in train:
        counts[r["source"]] += 1
    print(f"v2 train rows by source: {dict(counts)}")
    self_pairs = sum(r["ref_codes"] == r["codes"] for r in train)
    print(f"self-paired rows: {self_pairs}")

    _write(train, Path("data/processed/train_v2.parquet"))
    _write(held, Path("data/held_out/codemixed_eval_v2.parquet"))


if __name__ == "__main__":
    main()
