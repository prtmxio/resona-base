from pathlib import Path

import modal

app = modal.App("resona-hinglish-lora")

_SCRIPT_DIR = Path(__file__).parent

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        # Pinned exactly -- an unpinned ">=" let pip resolve to transformers
        # 5.x on a later image build, which removed TrainingArguments'
        # warmup_ratio outright and broke this script.
        "torch==2.8.0",
        "transformers==4.56.2",
        "peft",
        "datasets",
        "accelerate",
        "pyarrow<19",
    )
    .add_local_file(
        str(_SCRIPT_DIR / "finetune_lora.py"), remote_path="/root/train/finetune_lora.py"
    )
)

data_volume = modal.Volume.from_name("resona-data", create_if_missing=True)
checkpoint_volume = modal.Volume.from_name("resona-checkpoints", create_if_missing=True)

# v3: the v2 clips, with Hindi text re-phonemized from Devanagari (scripts/rebuild_corpus_v3.py).
# Separate run dir so it never resumes from v1 checkpoints.
RUN_NAME = "hinglish-lora-v3"


@app.function(
    image=image,
    gpu="A10G",
    cpu=8.0,
    timeout=5 * 60 * 60,
    volumes={"/data": data_volume, "/checkpoints": checkpoint_volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
def train():
    import subprocess
    import threading
    import time

    proc = subprocess.Popen(
        [
            "python",
            "-u",
            "/root/train/finetune_lora.py",
            "--train_parquet", "/data/train_v3.parquet",
            "--output_dir", "/checkpoints",
            "--run_name", RUN_NAME,
            "--save_steps", "100",
            # A10G has the VRAM to spare now that examples aren't padded to a
            # fixed 2048 -- bigger batches, fewer accumulation steps, better
            # GPU utilization per optimizer step.
            "--per_device_batch_size", "8",
            "--grad_accum_steps", "4",
        ],
    )

    # Modal's automatic background volume-commit is beta and only guaranteed
    # on a graceful shutdown, so commit explicitly every 60s -- a hard kill
    # (OOM, preemption, local Ctrl+C) loses at most the last 60s of progress
    # instead of every checkpoint since the run started.
    def _periodic_commit():
        while proc.poll() is None:
            time.sleep(60)
            checkpoint_volume.commit()

    threading.Thread(target=_periodic_commit, daemon=True).start()

    proc.wait()
    checkpoint_volume.commit()
    if proc.returncode != 0:
        raise RuntimeError(f"finetune_lora.py exited with code {proc.returncode}")


@app.local_entrypoint()
def main():
    train.remote()
