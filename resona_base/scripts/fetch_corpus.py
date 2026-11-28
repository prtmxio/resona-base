import argparse
import io
import os
import shutil
import tarfile
import time
import urllib.request
from pathlib import Path

import pyarrow.parquet as pq
import requests
from huggingface_hub import HfApi, hf_hub_download

_HINDI_REPO = "SPRINGLab/IndicTTS-Hindi"
_ENGLISH_DATASET_SERVER = "https://datasets-server.huggingface.co/rows"
_ENGLISH_REPO = "SPRINGLab/IndicTTS-English"
_SLR104_BASE = "https://www.openslr.org/resources/104"


def fetch_indictts_hindi(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    parquet_files = [
        f for f in api.list_repo_files(_HINDI_REPO, repo_type="dataset")
        if f.endswith(".parquet")
    ]
    print(f"{_HINDI_REPO}: {len(parquet_files)} parquet file(s)")

    # Downloaded one shard at a time into a scratch dir (not HF's hub cache,
    # which never auto-deletes) so we never hold the ~8.2GB of parquet and
    # the ~8GB of extracted wav/txt on disk at once.
    scratch = out_dir / ".parquet_scratch"
    scratch.mkdir(exist_ok=True)
    manifest_path = out_dir / "manifest.tsv"
    n = 0
    try:
        with manifest_path.open("w", encoding="utf-8") as manifest:
            for remote_path in parquet_files:
                local_parquet = hf_hub_download(
                    _HINDI_REPO, remote_path, repo_type="dataset", local_dir=scratch,
                )
                table = pq.read_table(local_parquet)
                genders = table.column("gender").to_pylist()
                texts = table.column("text").to_pylist()
                audios = table.column("audio").to_pylist()
                for gender, text, audio in zip(genders, texts, audios):
                    clip_id = f"hi_{n:06d}"
                    wav_path = out_dir / f"{clip_id}.wav"
                    if not wav_path.exists():
                        wav_path.write_bytes(audio["bytes"])
                        (out_dir / f"{clip_id}.txt").write_text(text, encoding="utf-8")
                    manifest.write(f"{clip_id}\t{gender}\n")
                    n += 1
                os.remove(local_parquet)
                print(f"  {remote_path}: {len(texts)} clips written (total {n})")
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    print(f"done: {n} clips in {out_dir}")


def _get_with_retry(url: str, params: dict | None = None, retries: int = 5, timeout: int = 60) -> requests.Response:
    for attempt in range(retries):
        try:
            resp = requests.get(url, params=params, timeout=timeout)
            resp.raise_for_status()
            return resp
        except requests.exceptions.RequestException as e:
            if attempt == retries - 1:
                raise
            wait = 2 ** attempt
            print(f"  request failed ({e}), retrying in {wait}s...")
            time.sleep(wait)


def fetch_indictts_english_subset(out_dir: Path, max_rows: int, page_size: int = 100) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    # Rows are fetched in dataset order with no skips, so the count of clips
    # already on disk is exactly the offset to resume from after a crash.
    n = len(list(out_dir.glob("en_*.wav")))
    if n:
        print(f"  resuming from clip {n} (found {n} already on disk)")
    offset = n
    while n < max_rows:
        length = min(page_size, max_rows - n)
        resp = _get_with_retry(
            _ENGLISH_DATASET_SERVER,
            params={
                "dataset": _ENGLISH_REPO,
                "config": "default",
                "split": "train",
                "offset": offset,
                "length": length,
            },
        )
        rows = resp.json()["rows"]
        if not rows:
            break
        for row in rows:
            text = row["row"]["text"]
            audio_url = row["row"]["audio"][0]["src"]
            clip_id = f"en_{n:06d}"
            wav_bytes = _get_with_retry(audio_url).content
            (out_dir / f"{clip_id}.wav").write_bytes(wav_bytes)
            (out_dir / f"{clip_id}.txt").write_text(text, encoding="utf-8")
            n += 1
        offset += length
        print(f"  {n}/{max_rows} clips fetched")
    print(f"done: {n} clips in {out_dir}")


def fetch_slr104(out_dir: Path, splits: tuple[str, ...] = ("train", "test")) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for split in splits:
        url = f"{_SLR104_BASE}/Hindi-English_{split}.tar.gz"
        print(f"downloading {url} ...")
        with urllib.request.urlopen(url) as resp:
            data = resp.read()
        print(f"  extracting into {out_dir / split} ...")
        with tarfile.open(fileobj=io.BytesIO(data)) as tar:
            tar.extractall(out_dir / split, filter="data")
    print(f"done: extracted into {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch M6a corpus sources into data/raw/")
    parser.add_argument(
        "--source", choices=["hindi", "english", "codemixed", "all"], default="all",
    )
    parser.add_argument("--out", type=Path, default=Path("data/raw"))
    parser.add_argument(
        "--english-max-rows", type=int, default=3000,
        help="IndicTTS-English is 78GB/151k rows total; only fetch this many rows as an EN mix-in.",
    )
    args = parser.parse_args()

    if args.source in ("hindi", "all"):
        fetch_indictts_hindi(args.out / "indictts_hindi")
    if args.source in ("english", "all"):
        fetch_indictts_english_subset(args.out / "indictts_english", args.english_max_rows)
    if args.source in ("codemixed", "all"):
        fetch_slr104(args.out / "slr104")


if __name__ == "__main__":
    main()
