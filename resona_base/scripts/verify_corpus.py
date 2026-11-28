import argparse
import random
from pathlib import Path

import pyarrow.parquet as pq
import soundfile as sf
import torch
from neucodec import NeuCodec


def _codes_to_wav(codec: NeuCodec, codes: list[int], device: str):
    # [F] -> [1, 1, F]: decode_code expects [B, 1, F].
    codes_t = torch.tensor(codes, dtype=torch.long).unsqueeze(0).unsqueeze(0).to(device)
    with torch.no_grad():
        # [1, 1, F] -> [1, 1, T] -> [T]
        audio = codec.decode_code(codes_t).squeeze(0).squeeze(0)
    return audio.cpu().numpy()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Round-trip-decode a random sample of M6a corpus rows for listening."
    )
    parser.add_argument("--parquet", type=Path, default=Path("data/processed/train.parquet"))
    parser.add_argument("--n", type=int, default=6)
    parser.add_argument("--out", type=Path, default=Path("data/processed/_verify_samples"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    table = pq.read_table(args.parquet)
    random.seed(args.seed)
    indices = random.sample(range(table.num_rows), min(args.n, table.num_rows))
    sample = table.take(indices).to_pylist()

    device = "cpu"
    codec = NeuCodec.from_pretrained("neuphonic/neucodec").eval().to(device)

    args.out.mkdir(parents=True, exist_ok=True)
    for i, row in enumerate(sample):
        ref_audio = _codes_to_wav(codec, row["ref_codes"], device)
        target_audio = _codes_to_wav(codec, row["codes"], device)
        sf.write(args.out / f"{i:02d}_ref.wav", ref_audio, 24_000)
        sf.write(args.out / f"{i:02d}_target.wav", target_audio, 24_000)
        print(f"[{i:02d}] ref_phones:   {row['ref_text']}")
        print(f"[{i:02d}] target_phones: {row['text']}")
        print(f"[{i:02d}] source={row['source']} speaker={row['speaker']}")
        print()

    print(f"wrote {len(sample)} ref/target .wav pairs -> {args.out}")


if __name__ == "__main__":
    main()
