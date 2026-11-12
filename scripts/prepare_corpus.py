import argparse
import multiprocessing
import os
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf
import torch
from neucodec import NeuCodec
from phonemizer.backend import EspeakBackend
from transformers import AutoTokenizer

from resona_base.phonemize_hi import HinglishPhonemizer
from resona_base.romanize_hi import romanize_mixed
from resona_base.util import to_mono_16k

# NeuTTS's actual tokenizer is gated (neuphonic/neutts-air); it's just this
# base tokenizer plus a handful of added special tokens past the end of the
# vocab, so ordinary/phoneme text tokenizes identically either way.
_TOKENIZER_REPO = "Qwen/Qwen2.5-0.5B"
# Measured from the vendor's literal chat template: "user: Convert the text
# to speech:\nassistant:" (10 tokens) + 4 special markers (TEXT_PROMPT_START/
# END, SPEECH_GENERATION_START/END).
_FIXED_TEMPLATE_OVERHEAD = 14
_TOKEN_BUDGET = 2048
# NeuCodec's fixed frame rate -- one codec token per 20ms, confirmed from how
# _apply_chat_template packs each frame as its own atomic token string
# (<|speech_{i}|>), i.e. 1 frame = 1 LM token by construction.
_CODEC_HZ = 50
_MIN_DUR = 0.5
_MAX_DUR = 20.0

_ESPEAK_KWARGS = dict(
    preserve_punctuation=True,
    with_stress=True,
    words_mismatch="ignore",
    language_switch="remove-flags",
)


@dataclass
class Utterance:
    uid: str
    source: str  # "hindi" | "english" | "slr104"
    speaker: str | None
    raw_text: str  # devanagari+latin mixed (hindi/slr104) or plain english
    duration: float
    audio_ref: object  # Path (indictts) or (wav_path, start_sec, end_sec) (slr104)


def _basic_filter(text: str) -> bool:
    t = text.strip()
    if not (3 <= len(t) <= 400):
        return False
    alnum = sum(c.isalnum() for c in t)
    return alnum / max(len(t), 1) >= 0.5


def index_indictts_hindi(raw_dir: Path, limit: int | None) -> list[Utterance]:
    manifest = raw_dir / "manifest.tsv"
    genders = dict(line.split("\t") for line in manifest.read_text(encoding="utf-8").splitlines())
    out = []
    for wav_path in sorted(raw_dir.glob("hi_*.wav")):
        clip_id = wav_path.stem
        text = (raw_dir / f"{clip_id}.txt").read_text(encoding="utf-8")
        if not _basic_filter(text):
            continue
        info = sf.info(wav_path)
        dur = info.frames / info.samplerate
        if not (_MIN_DUR <= dur <= _MAX_DUR):
            continue
        out.append(Utterance(clip_id, "hindi", f"hi_g{genders.get(clip_id, '?')}", text, dur, wav_path))
        if limit and len(out) >= limit:
            break
    return out


def index_indictts_english(raw_dir: Path, limit: int | None) -> list[Utterance]:
    out = []
    for wav_path in sorted(raw_dir.glob("en_*.wav")):
        clip_id = wav_path.stem
        text = (raw_dir / f"{clip_id}.txt").read_text(encoding="utf-8")
        if not _basic_filter(text):
            continue
        info = sf.info(wav_path)
        dur = info.frames / info.samplerate
        if not (_MIN_DUR <= dur <= _MAX_DUR):
            continue
        out.append(Utterance(clip_id, "english", None, text, dur, wav_path))
        if limit and len(out) >= limit:
            break
    return out


def index_slr104(raw_dir: Path, limit: int | None) -> list[Utterance]:
    base = raw_dir / "train" / "train"
    t = base / "transcripts"
    wav_scp = dict(line.split(maxsplit=1) for line in (t / "wav.scp").read_text(encoding="utf-8").splitlines())
    utt2spk = dict(line.split() for line in (t / "utt2spk").read_text(encoding="utf-8").splitlines())
    texts = dict(
        line.split(maxsplit=1) for line in (t / "text").read_text(encoding="utf-8").splitlines() if " " in line
    )
    out = []
    for line in (t / "segments").read_text(encoding="utf-8").splitlines():
        uid, rid, start, end = line.split()
        start, end = float(start), float(end)
        dur = end - start
        if not (_MIN_DUR <= dur <= _MAX_DUR):
            continue
        text = texts.get(uid, "")
        if not _basic_filter(text):
            continue
        wav_path = base / wav_scp[rid]
        out.append(Utterance(uid, "slr104", utt2spk.get(uid, uid), text, dur, (wav_path, start, end)))
        if limit and len(out) >= limit:
            break
    return out


def build_pairs(utterances: list[Utterance], rng: random.Random) -> list[tuple[Utterance, Utterance]]:
    by_speaker: dict[str, list[Utterance]] = {}
    for u in utterances:
        key = u.speaker if u.speaker is not None else u.uid
        by_speaker.setdefault(key, []).append(u)

    pairs = []
    for group in by_speaker.values():
        if len(group) == 1:
            u = group[0]
            if u.source == "english":
                # No real speaker labels for this source -- self-pair. It's
                # only here to fight catastrophic forgetting, not to
                # rehearse cloning, so ref==target is an acceptable stand-in.
                pairs.append((u, u))
            continue
        shuffled = group[:]
        rng.shuffle(shuffled)
        for i, target in enumerate(shuffled):
            ref = shuffled[(i + 1) % len(shuffled)]
            pairs.append((ref, target))
    return pairs


def _phonemize(u: Utterance, hi_phon: HinglishPhonemizer, en_backend: EspeakBackend) -> str:
    if u.source == "english":
        return en_backend.phonemize([u.raw_text])[0].strip()
    romanized = romanize_mixed(u.raw_text)
    return hi_phon.phonemize(romanized)


def _load_audio_16k(u: Utterance, recording_cache: dict) -> np.ndarray:
    if u.source == "slr104":
        wav_path, start, end = u.audio_ref
        key = str(wav_path)
        if key not in recording_cache:
            recording_cache.clear()  # only ever hold one long recording in memory
            audio, sr = sf.read(wav_path, dtype="float32")
            recording_cache[key] = (audio, sr)
        audio, sr = recording_cache[key]
        clip = audio[round(start * sr): round(end * sr)]
        return to_mono_16k(clip, sr)
    audio, sr = sf.read(u.audio_ref, dtype="float32")
    return to_mono_16k(audio, sr)


class HalfPrecisionNeuCodec(NeuCodec):
    # Only the two big encoder submodules get halved: semantic_model
    # (facebook/w2v-bert-2.0, ~580M params, ~2.3GB fp32) and CodecEnc --
    # together they're most of this model's footprint on a 4GB card.
    # fc_prior and generator (the FSQ quantizer + vocoder) stay fp32:
    # vector_quantize_pytorch's residual FSQ does its rounding step
    # internally in fp32 regardless of the module's own dtype and hands
    # back an fp32 tensor, so if generator's Linear layers were half,
    # project_out would get an fp32 input against half weights and crash
    # with exactly the dtype-mismatch error this avoids.
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.semantic_model = self.semantic_model.half()
        self.CodecEnc = self.CodecEnc.half()

    def encode_code(self, audio_or_path: torch.Tensor | Path | str) -> torch.Tensor:
        y = self._prepare_audio(audio_or_path)
        all_semantic_features = []
        for i in range(y.size(0)):
            semantic_features = (
                self.feature_extractor(
                    y[i, :].cpu(),
                    sampling_rate=16_000,
                    return_tensors="pt",
                )
                .input_features.to(self.device)
                .half()
            )
            all_semantic_features.append(semantic_features)
        semantic_features = torch.vstack(all_semantic_features)

        # CodecEnc is half; cast its output back to fp32 before it meets
        # fp32 fc_prior/SemanticEncoder_module downstream.
        acoustic_emb = self.CodecEnc(y.to(self.device).half()).float()
        acoustic_emb = acoustic_emb.transpose(1, 2)

        semantic_output = (
            self.semantic_model(semantic_features[:])
            .hidden_states[16]
            .transpose(1, 2)
            .float()
        )
        semantic_encoded = self.SemanticEncoder_module(semantic_output)

        if acoustic_emb.shape[-1] != semantic_encoded.shape[-1]:
            min_len = min(acoustic_emb.shape[-1], semantic_encoded.shape[-1])
            acoustic_emb = acoustic_emb[:, :, :min_len]
            semantic_encoded = semantic_encoded[:, :, :min_len]
        concat_emb = torch.cat([semantic_encoded, acoustic_emb], dim=1)
        concat_emb = self.fc_prior(concat_emb.transpose(1, 2)).transpose(1, 2)

        _, fsq_codes, _ = self.generator(concat_emb, vq=True)
        return fsq_codes


def _encode_tensor(codec: NeuCodec, audio_16k: np.ndarray, device: str) -> list[int]:
    # [T] -> [1, 1, T]: NeuCodec's tensor-input path expects [B, 1, T].
    wav_tensor = torch.from_numpy(audio_16k).float().unsqueeze(0).unsqueeze(0).to(device)
    with torch.no_grad():
        # [1, 1, T] -> [1, 1, F] -> [F]
        codes = codec.encode_code(audio_or_path=wav_tensor).squeeze(0).squeeze(0)
    return codes.cpu().tolist()


# One NeuCodec instance per worker process, built once by the pool
# initializer so model load cost isn't paid per clip.
_worker_codec: NeuCodec | None = None


def _init_cpu_worker() -> None:
    global _worker_codec
    _worker_codec = NeuCodec.from_pretrained("neuphonic/neucodec").eval().to("cpu")


def _encode_worker(item: tuple[str, np.ndarray]) -> tuple[str, list[int]]:
    uid, audio_16k = item
    return uid, _encode_tensor(_worker_codec, audio_16k, "cpu")


def _iter_audio(items: list[tuple[str, Utterance]], recording_cache: dict):
    for uid, u in items:
        yield uid, _load_audio_16k(u, recording_cache)


def _write_parquet(records: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.table({
        "ref_text": [r["ref_text"] for r in records],
        "ref_codes": [r["ref_codes"] for r in records],
        "text": [r["text"] for r in records],
        "codes": [r["codes"] for r in records],
        "source": [r["source"] for r in records],
        "speaker": [r["speaker"] for r in records],
    })
    pq.write_table(table, path)
    print(f"  wrote {len(records)} rows -> {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the M6a Hinglish training corpus from data/raw/")
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--processed-out", type=Path, default=Path("data/processed"))
    parser.add_argument("--held-out-out", type=Path, default=Path("data/held_out"))
    parser.add_argument("--held-out-frac", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--limit", type=int, default=None,
        help="index only this many utterances per source (debug/smoke-test)",
    )
    parser.add_argument(
        "--workers", type=int, default=max(1, (os.cpu_count() or 4) - 1),
        help="CPU worker processes for NeuCodec encoding when GPU can't fit the model",
    )
    args = parser.parse_args()
    rng = random.Random(args.seed)

    utterances = (
        index_indictts_hindi(args.raw / "indictts_hindi", args.limit)
        + index_indictts_english(args.raw / "indictts_english", args.limit)
        + index_slr104(args.raw / "slr104", args.limit)
    )
    print(f"indexed {len(utterances)} utterances")

    pairs = build_pairs(utterances, rng)
    print(f"built {len(pairs)} speaker-paired candidates")

    tokenizer = AutoTokenizer.from_pretrained(_TOKENIZER_REPO)
    hi_phon = HinglishPhonemizer()
    en_backend = EspeakBackend(language="en-us", **_ESPEAK_KWARGS)

    accepted = []
    phon_cache: dict[str, str] = {}

    def phones_for(u: Utterance) -> str:
        if u.uid not in phon_cache:
            phon_cache[u.uid] = _phonemize(u, hi_phon, en_backend)
        return phon_cache[u.uid]

    for ref, target in pairs:
        ref_phones = phones_for(ref)
        target_phones = phones_for(target)
        ref_tok = len(tokenizer.encode(ref_phones, add_special_tokens=False))
        target_tok = len(tokenizer.encode(target_phones, add_special_tokens=False))
        ref_codec_est = round(ref.duration * _CODEC_HZ)
        target_codec_est = round(target.duration * _CODEC_HZ)
        total = _FIXED_TEMPLATE_OVERHEAD + ref_tok + target_tok + ref_codec_est + target_codec_est
        if total > _TOKEN_BUDGET:
            continue
        accepted.append((ref, target, ref_phones, target_phones))
    print(f"{len(accepted)}/{len(pairs)} pairs within the {_TOKEN_BUDGET}-token budget")

    unique: dict[str, Utterance] = {}
    for ref, target, _, _ in accepted:
        unique[ref.uid] = ref
        unique[target.uid] = target
    print(f"{len(unique)} unique clips need encoding")

    recording_cache: dict = {}
    codes_cache: dict[str, list[int]] = {}

    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_codec = None
    if device == "cuda":
        print("probing GPU (fp16) with one clip ...")
        gpu_codec = HalfPrecisionNeuCodec.from_pretrained("neuphonic/neucodec").eval().to(device)
        probe_uid, probe_u = next(iter(unique.items()))
        probe_audio = _load_audio_16k(probe_u, recording_cache)
        try:
            codes_cache[probe_uid] = _encode_tensor(gpu_codec, probe_audio, device)
            print("  GPU OK -- encoding the rest on GPU")
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            gpu_codec = None
            print("  CUDA OOM on the first clip even at fp16 -- GPU can't fit this model here, encoding on CPU instead")

    remaining = [(uid, u) for uid, u in unique.items() if uid not in codes_cache]

    if gpu_codec is not None:
        for i, (uid, u) in enumerate(remaining):
            audio_16k = _load_audio_16k(u, recording_cache)
            try:
                codes_cache[uid] = _encode_tensor(gpu_codec, audio_16k, device)
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                print(f"  CUDA OOM after {len(codes_cache)} clips -- switching the rest to CPU workers")
                gpu_codec = None
                remaining = remaining[i:]
                break
            if (i + 1) % 500 == 0:
                print(f"  encoded {len(codes_cache)}/{len(unique)}")
            if (i + 1) % 200 == 0:
                torch.cuda.empty_cache()
        else:
            remaining = []

    if gpu_codec is None and remaining:
        print(f"encoding {len(remaining)} clips on CPU across {args.workers} workers ...")
        work_items = _iter_audio(remaining, recording_cache)
        ctx = multiprocessing.get_context("spawn")
        try:
            with ctx.Pool(args.workers, initializer=_init_cpu_worker) as pool:
                for i, (uid, codes) in enumerate(pool.imap_unordered(_encode_worker, work_items)):
                    codes_cache[uid] = codes
                    if (i + 1) % 500 == 0:
                        print(f"  encoded {len(codes_cache)}/{len(unique)}")
        except KeyboardInterrupt:
            print(f"  interrupted after {len(codes_cache)}/{len(unique)} clips -- writing what's encoded so far")

    records = []
    for ref, target, ref_phones, target_phones in accepted:
        if ref.uid not in codes_cache or target.uid not in codes_cache:
            continue
        records.append({
            "ref_text": ref_phones,
            "ref_codes": codes_cache[ref.uid],
            "text": target_phones,
            "codes": codes_cache[target.uid],
            "source": target.source,
            "speaker": target.speaker,
        })

    slr_records = [r for r in records if r["source"] == "slr104"]
    other_records = [r for r in records if r["source"] != "slr104"]
    rng.shuffle(slr_records)
    held_out_n = max(1, int(len(slr_records) * args.held_out_frac)) if slr_records else 0
    held_out = slr_records[:held_out_n]
    train = other_records + slr_records[held_out_n:]

    _write_parquet(train, args.processed_out / "train.parquet")
    if held_out:
        _write_parquet(held_out, args.held_out_out / "codemixed_eval.parquet")


if __name__ == "__main__":
    main()
