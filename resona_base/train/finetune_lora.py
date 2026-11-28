import argparse
from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)
from torch.utils.checkpoint import checkpoint

_BASE_MODEL = "neuphonic/neutts-air"
_MAX_SEQ_LEN = 2048
_IGNORE_INDEX = -100
_CE_CHUNK_TOKENS = 2048


def load_base_model():
    return AutoModelForCausalLM.from_pretrained(_BASE_MODEL, dtype=torch.bfloat16)


def _build_example(
    sample,
    tokenizer,
    prefix_ids,
    mid_ids,
    text_prompt_start,
    text_prompt_end,
    speech_gen_start,
    speech_gen_end,
    max_seq_len,
):
    text_ids = tokenizer.encode(f"{sample['ref_text']} {sample['text']}", add_special_tokens=False)
    ref_code_ids = tokenizer.encode(
        "".join(f"<|speech_{i}|>" for i in sample["ref_codes"]), add_special_tokens=False
    )
    target_code_ids = tokenizer.encode(
        "".join(f"<|speech_{i}|>" for i in sample["codes"]), add_special_tokens=False
    )

    # Mirrors NeuTTS's own _apply_chat_template (vendor/neutts-air/neutts/
    # neutts.py) exactly, so training sees the same prompt NeuTTS builds at
    # inference: ref codes sit right after <|SPEECH_GENERATION_START|> with
    # no boundary token before target codes continue the same token stream.
    ids = (
        prefix_ids
        + [text_prompt_start] + text_ids + [text_prompt_end]
        + mid_ids
        + [speech_gen_start] + ref_code_ids + target_code_ids + [speech_gen_end]
    )
    target_start = len(ids) - len(target_code_ids) - 1

    valid = True
    if len(ids) > max_seq_len:
        ids = ids[:max_seq_len]
        valid = target_start < max_seq_len

    # No padding here -- examples stay at their natural length so
    # group_by_length can bucket similar-length rows together and the
    # collator pads only to each batch's own max, not a fixed 2048.
    safe_start = min(target_start, len(ids))
    labels = [_IGNORE_INDEX] * len(ids)
    labels[safe_start:] = ids[safe_start:]

    return {"input_ids": ids, "labels": labels, "length": len(ids), "valid": valid}


def _make_collator(pad_id):
    def collate(batch):
        max_len = max(ex["length"] for ex in batch)
        input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
        labels = torch.full((len(batch), max_len), _IGNORE_INDEX, dtype=torch.long)
        attention_mask = torch.zeros((len(batch), max_len), dtype=torch.long)
        for i, ex in enumerate(batch):
            n = ex["length"]
            input_ids[i, :n] = torch.tensor(ex["input_ids"], dtype=torch.long)
            labels[i, :n] = torch.tensor(ex["labels"], dtype=torch.long)
            attention_mask[i, :n] = 1
        return {"input_ids": input_ids, "labels": labels, "attention_mask": attention_mask}

    return collate


def _chunk_ce_sum(hidden, targets, weight):
    # (n, H) @ (H, V) -> (n, V), upcast to fp32 for the softmax like the stock HF loss
    logits = F.linear(hidden, weight).float()
    return F.cross_entropy(logits, targets, reduction="sum")


class _TargetOnlyLossTrainer(Trainer):
    # Stock Qwen2ForCausalLM.forward materializes fp32 logits for every position:
    # (B, T, 217652) is 26.6 GiB at B=16, T=2048. Loss only lives on the target
    # codes, so project just those hidden states, in checkpointed chunks.
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        causal_lm = self.accelerator.unwrap_model(model).get_base_model()
        labels = inputs["labels"]
        with torch.autocast(device_type=labels.device.type, dtype=torch.bfloat16):
            hidden = causal_lm.model(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                use_cache=False,
            ).last_hidden_state

        # position t predicts token t+1: hidden (B, T-1, H) aligns with labels (B, T-1)
        shift_labels = labels[:, 1:]
        mask = shift_labels != _IGNORE_INDEX
        # boolean-mask select flattens: (B, T-1, H) -> (N, H), (B, T-1) -> (N,)
        target_hidden = hidden[:, :-1][mask]
        targets = shift_labels[mask]

        weight = causal_lm.lm_head.weight
        loss_sum = torch.zeros((), device=hidden.device, dtype=torch.float32)
        for start in range(0, targets.numel(), _CE_CHUNK_TOKENS):
            end = start + _CE_CHUNK_TOKENS
            # recompute each chunk's logits in backward instead of keeping them all alive
            loss_sum = loss_sum + checkpoint(
                _chunk_ce_sum, target_hidden[start:end], targets[start:end], weight, use_reentrant=False
            )

        # same normalization as the stock loss, so Trainer's grad-accum scaling stays correct
        loss = loss_sum / (num_items_in_batch if num_items_in_batch is not None else targets.numel())
        return (loss, None) if return_outputs else loss


def main() -> None:
    parser = argparse.ArgumentParser(
        description="LoRA fine-tune NeuTTS's Qwen2.5-0.5B backbone on the M6a Hinglish corpus."
    )
    parser.add_argument("--train_parquet", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--run_name", type=str, default="hinglish-lora")
    parser.add_argument("--lora_rank", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--per_device_batch_size", type=int, default=2)
    parser.add_argument("--grad_accum_steps", type=int, default=8)
    parser.add_argument("--save_steps", type=int, default=500)
    parser.add_argument("--max_seq_len", type=int, default=_MAX_SEQ_LEN)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(_BASE_MODEL)
    model = load_base_model()

    lora_config = LoraConfig(
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.gradient_checkpointing_enable()
    # With the base model frozen, grad-checkpointed layers need an explicit
    # requires_grad on the embedding output, or the LoRA grads in the first
    # checkpointed layer silently fail to flow -- PEFT + grad checkpointing
    # footgun, not optional here.
    model.enable_input_require_grads()
    model.print_trainable_parameters()

    # Constant across every row -- tokenize once here rather than inside
    # _build_example, which otherwise re-encodes the same fixed strings on
    # all ~49k rows.
    build_example = partial(
        _build_example,
        tokenizer=tokenizer,
        prefix_ids=tokenizer.encode("user: Convert the text to speech:", add_special_tokens=False),
        mid_ids=tokenizer.encode("\nassistant:", add_special_tokens=False),
        text_prompt_start=tokenizer.convert_tokens_to_ids("<|TEXT_PROMPT_START|>"),
        text_prompt_end=tokenizer.convert_tokens_to_ids("<|TEXT_PROMPT_END|>"),
        speech_gen_start=tokenizer.convert_tokens_to_ids("<|SPEECH_GENERATION_START|>"),
        speech_gen_end=tokenizer.convert_tokens_to_ids("<|SPEECH_GENERATION_END|>"),
        max_seq_len=args.max_seq_len,
    )

    dataset = load_dataset("parquet", data_files=str(args.train_parquet), split="train")
    dataset = dataset.map(build_example, remove_columns=dataset.column_names, num_proc=8)
    dataset = dataset.filter(lambda x: x["valid"]).remove_columns("valid")

    run_dir = args.output_dir / args.run_name
    training_args = TrainingArguments(
        output_dir=str(run_dir),
        do_train=True,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        num_train_epochs=args.epochs,
        bf16=True,
        tf32=True,
        optim="adamw_torch_fused",
        per_device_train_batch_size=args.per_device_batch_size,
        gradient_accumulation_steps=args.grad_accum_steps,
        warmup_ratio=0.03,
        save_steps=args.save_steps,
        save_strategy="steps",
        save_total_limit=3,
        logging_steps=50,
        dataloader_drop_last=True,
        dataloader_num_workers=8,
        group_by_length=True,
        length_column_name="length",
        remove_unused_columns=False,
        report_to=[],
    )

    trainer = _TargetOnlyLossTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=_make_collator(tokenizer.pad_token_id),
    )

    has_checkpoint = run_dir.exists() and any(run_dir.glob("checkpoint-*"))
    trainer.train(resume_from_checkpoint=has_checkpoint)
    trainer.save_model(str(run_dir))
    tokenizer.save_pretrained(str(run_dir))


if __name__ == "__main__":
    main()
