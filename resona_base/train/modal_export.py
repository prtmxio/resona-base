import json
from pathlib import Path

import modal

app = modal.App("resona-hinglish-export")

_SCRIPT_DIR = Path(__file__).parent
_LLAMA_CPP_TAG = "b6500"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "cmake", "build-essential")
    .pip_install(
        "torch==2.8.0",
        "transformers==4.56.2",
        "peft",
        "datasets",
        "accelerate",
        "pyarrow<19",
        "numpy",
        "sentencepiece",
        "protobuf",
        "safetensors",
        "pyyaml",
        "tqdm",
        "requests",
        "mistral-common",
    )
    # llama.cpp pinned to a build tag: convert_hf_to_gguf.py turns the merged
    # HF checkpoint into a GGUF, llama-quantize takes it f16 -> Q4_0 so the
    # LoRA backbone ships in the same format as the stock one it's compared to.
    .run_commands(
        f"git clone --depth 1 --branch {_LLAMA_CPP_TAG} https://github.com/ggml-org/llama.cpp /opt/llama.cpp",
        "cmake -S /opt/llama.cpp -B /opt/llama.cpp/build -DGGML_NATIVE=OFF -DLLAMA_CURL=OFF",
        "cmake --build /opt/llama.cpp/build --target llama-quantize -j8",
    )
    .add_local_file(str(_SCRIPT_DIR / "finetune_lora.py"), remote_path="/root/train/finetune_lora.py")
    .add_local_file(
        str(_SCRIPT_DIR / "fix_gguf_speech_tokens.py"), remote_path="/root/train/fix_gguf_speech_tokens.py"
    )
)

data_volume = modal.Volume.from_name("resona-data")
checkpoint_volume = modal.Volume.from_name("resona-checkpoints")

RUN_DIR = "/checkpoints/hinglish-lora-v3"
EXPORT_DIR = "/checkpoints/export-v3"


def _target_ce_sum(causal_lm, inputs):
    import torch
    import torch.nn.functional as F

    from finetune_lora import _CE_CHUNK_TOKENS, _IGNORE_INDEX

    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        hidden = causal_lm.model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            use_cache=False,
        ).last_hidden_state

    # same target-only loss as training: hidden (B, T-1, H) predicts labels (B, T-1)
    shift_labels = inputs["labels"][:, 1:]
    mask = shift_labels != _IGNORE_INDEX
    # (B, T-1, H) -> (N, H), (B, T-1) -> (N,)
    target_hidden = hidden[:, :-1][mask]
    targets = shift_labels[mask]

    total = 0.0
    for start in range(0, targets.numel(), _CE_CHUNK_TOKENS):
        end = start + _CE_CHUNK_TOKENS
        # (n, H) @ (H, V) -> (n, V), fp32 for the softmax
        logits = F.linear(target_hidden[start:end], causal_lm.lm_head.weight).float()
        total += F.cross_entropy(logits, targets[start:end], reduction="sum").item()
    return total, targets.numel()


def _heldout_loss(causal_lm, examples, collate, batch_size=16):
    import torch

    causal_lm.eval()
    loss_sum, n_tokens = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(examples), batch_size):
            batch = {k: v.cuda() for k, v in collate(examples[i : i + batch_size]).items()}
            s, n = _target_ce_sum(causal_lm, batch)
            loss_sum += s
            n_tokens += n
    return loss_sum / n_tokens


def _merge_lora(model, scale: float):
    from peft import PeftModel
    from peft.tuners.lora import LoraLayer

    peft_model = PeftModel.from_pretrained(model, RUN_DIR)
    # merge adds scaling * (B @ A) to each frozen weight; shrinking scaling
    # applies only part of the learned correction -- 0 is stock, 1 is the
    # full LoRA -- with no retraining.
    for module in peft_model.modules():
        if isinstance(module, LoraLayer):
            for adapter in module.scaling:
                module.scaling[adapter] *= scale
    return peft_model.merge_and_unload()


@app.function(
    image=image,
    gpu="A10G",
    cpu=8.0,
    timeout=60 * 60,
    volumes={"/data": data_volume, "/checkpoints": checkpoint_volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
def export(stock_only: bool = False, merge_only: bool = False, scale: float = 1.0):
    import math
    import os
    import subprocess
    import sys
    from functools import partial

    import pyarrow.parquet as pq
    import torch
    from transformers import AutoTokenizer

    sys.path.insert(0, "/root/train")
    from finetune_lora import _BASE_MODEL, _MAX_SEQ_LEN, _build_example, _make_collator, load_base_model

    tokenizer = AutoTokenizer.from_pretrained(_BASE_MODEL)
    build = partial(
        _build_example,
        tokenizer=tokenizer,
        prefix_ids=tokenizer.encode("user: Convert the text to speech:", add_special_tokens=False),
        mid_ids=tokenizer.encode("\nassistant:", add_special_tokens=False),
        text_prompt_start=tokenizer.convert_tokens_to_ids("<|TEXT_PROMPT_START|>"),
        text_prompt_end=tokenizer.convert_tokens_to_ids("<|TEXT_PROMPT_END|>"),
        speech_gen_start=tokenizer.convert_tokens_to_ids("<|SPEECH_GENERATION_START|>"),
        speech_gen_end=tokenizer.convert_tokens_to_ids("<|SPEECH_GENERATION_END|>"),
        max_seq_len=_MAX_SEQ_LEN,
    )
    rows = pq.read_table("/data/codemixed_eval_v3.parquet").to_pylist()
    examples = [ex for ex in map(build, rows) if ex["valid"]]
    # length-sorted so each batch pads to roughly its own size
    examples.sort(key=lambda ex: ex["length"])
    collate = _make_collator(tokenizer.pad_token_id)

    model = load_base_model().cuda()
    if merge_only:
        # Unquantized bf16 copy of the merged model, to run through NeuTTS's
        # torch path locally -- separates "the LoRA is bad" from "the
        # GGUF/Q4 conversion broke it".
        merged_hf = f"{EXPORT_DIR}/merged-hf"
        _merge_lora(model, scale).save_pretrained(merged_hf)
        tokenizer.save_pretrained(merged_hf)
        checkpoint_volume.commit()
        return {"merged_hf": merged_hf}
    stock_loss = _heldout_loss(model, examples, collate)
    print(f"held-out stock loss={stock_loss:.4f}", flush=True)
    if stock_only:
        return {"n_examples": len(examples), "stock_loss": stock_loss, "stock_ppl": math.exp(stock_loss)}

    # Fold the LoRA deltas (B @ A * alpha/r) into the frozen base weights so
    # the result is a plain Qwen2ForCausalLM that GGUF conversion understands.
    model = _merge_lora(model, scale)
    lora_loss = _heldout_loss(model, examples, collate)
    print(f"held-out lora  loss={lora_loss:.4f}", flush=True)

    merged_dir = "/tmp/merged"
    model.save_pretrained(merged_dir)
    tokenizer.save_pretrained(merged_dir)

    Path(EXPORT_DIR).mkdir(parents=True, exist_ok=True)
    f16_path = "/tmp/neutts-hinglish-f16.gguf"
    # Q8_0, not Q4_0: on v1, Q4 alone turned 7/12 silent clips into 11/12.
    suffix = "" if scale == 1.0 else f"-s{round(scale * 100):03d}"
    q8_path = f"{EXPORT_DIR}/neutts-hinglish-v3{suffix}-Q8_0.gguf"
    subprocess.run(
        ["python", "/opt/llama.cpp/convert_hf_to_gguf.py", merged_dir, "--outtype", "f16", "--outfile", f16_path],
        check=True,
    )
    subprocess.run(["/opt/llama.cpp/build/bin/llama-quantize", f16_path, q8_path, "Q8_0"], check=True)
    subprocess.run(
        ["python", "/root/train/fix_gguf_speech_tokens.py", q8_path],
        env={**os.environ, "PYTHONPATH": "/opt/llama.cpp/gguf-py"},
        check=True,
    )

    result = {
        "n_examples": len(examples),
        "scale": scale,
        "stock_loss": stock_loss,
        "lora_loss": lora_loss,
        "stock_ppl": math.exp(stock_loss),
        "lora_ppl": math.exp(lora_loss),
    }
    Path(f"{EXPORT_DIR}/heldout{suffix}.json").write_text(json.dumps(result, indent=2))
    checkpoint_volume.commit()
    return result


@app.local_entrypoint()
def main(stock_only: bool = False, merge_only: bool = False, scale: float = 1.0):
    result = export.remote(stock_only=stock_only, merge_only=merge_only, scale=scale)
    print(json.dumps(result, indent=2))
