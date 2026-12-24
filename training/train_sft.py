#!/usr/bin/env python3
"""
Improved DeepSeek-Coder-6.7B (and Qwen2.5-Coder) SFT trainer with:
- Exact completion-only loss masking (works reliably on trl==0.15.2+)
- Safe distinct pad_token mapping (uses built-in <pad> on DeepSeek-Coder / <|endoftext|> on Qwen
  without resizing embeddings, so EOS always receives loss)
- Consistent base-model prompt (`### Instruction` / `### Response` + open ```python fence)
  matching Colab HF evaluation and Ollama GGUF inference character-for-character
- Automatic GPU-tier profile selection (Colab T4 16GB, L4 24GB, A100 40GB/80GB)
- Real 30-step smoke test with non-zero lora_B and label-mask assertions
- Automatic checkpoint resume for Colab disconnect safety
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional


DEFAULT_BASE_MODEL = "deepseek-ai/deepseek-coder-6.7b-base"

PROFILES = {
    "colab_t4": {
        "model": DEFAULT_BASE_MODEL,
        "load_in_4bit": True,
        "max_seq_length": 2048,
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": 16,
        "lora_r": 32,
        "lora_alpha": 32,
        "learning_rate": 1e-4,
    },
    "colab_l4": {
        "model": DEFAULT_BASE_MODEL,
        "load_in_4bit": True,
        "max_seq_length": 3072,
        "per_device_train_batch_size": 2,
        "gradient_accumulation_steps": 16,
        "lora_r": 32,
        "lora_alpha": 32,
        "learning_rate": 1e-4,
    },
    "a100_40gb": {
        "model": DEFAULT_BASE_MODEL,
        "load_in_4bit": False,  # 6.7B pure bf16 LoRA fits easily on 40 GB VRAM
        "max_seq_length": 4096,
        "per_device_train_batch_size": 4,
        "gradient_accumulation_steps": 8,
        "lora_r": 32,
        "lora_alpha": 32,
        "learning_rate": 1e-4,
    },
    "a100_80gb": {
        "model": DEFAULT_BASE_MODEL,
        "load_in_4bit": False,  # Pure bf16 LoRA
        "max_seq_length": 4096,
        "per_device_train_batch_size": 8,
        "gradient_accumulation_steps": 4,
        "lora_r": 32,
        "lora_alpha": 32,
        "learning_rate": 1e-4,
    },
}


def detect_gpu_profile(vram_gb: float) -> str:
    """Choose a safe hardware profile from GPU VRAM."""
    if vram_gb >= 70:
        return "a100_80gb"
    if vram_gb >= 35:
        return "a100_40gb"
    if vram_gb >= 20:
        return "colab_l4"
    return "colab_t4"


def configure_tokenizer_pad_token(tokenizer: Any) -> str:
    """
    Ensure tokenizer has a pad_token distinct from eos_token WITHOUT resizing embeddings
    when a built-in pad/unused token exists (e.g. `<pad>` ID 32018 on DeepSeek-Coder,
    `<|endoftext|>` ID 151643 on Qwen2.5-Coder).
    """
    eos_id = getattr(tokenizer, "eos_token_id", None)
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if tokenizer.pad_token is not None and pad_id is not None and pad_id != eos_id:
        return str(tokenizer.pad_token)

    vocab = tokenizer.get_vocab() if hasattr(tokenizer, "get_vocab") else {}
    for candidate in ("<pad>", "<|endoftext|>", "<|pad|>", "<unk>"):
        if candidate in vocab and vocab[candidate] != eos_id:
            tokenizer.pad_token = candidate
            return candidate

    tokenizer.add_special_tokens({"pad_token": "<|pad|>"})
    return "<|pad|>"


def format_base_model_pair(
    user_content: str,
    assistant_content: str,
    bos_token: str = "",
    eos_token: str = "",
) -> tuple[str, str]:
    """
    Canonical prompt/completion formatting for pretrained base models (such as
    `deepseek-ai/deepseek-coder-6.7b-base`) without a chat template.

    Opens the ```python fence inside the prompt so both raw base and fine-tuned
    models start writing Python code on token 1 and stop cleanly at ``` + EOS.
    """
    prompt_text = (
        f"{bos_token}### Instruction:\n"
        f"{user_content.strip()}\n\n"
        "### Response:\n"
        "```python\n"
    )
    body = assistant_content.strip()
    if body.startswith("```python"):
        body = body[len("```python"):].lstrip("\r\n")
    elif body.startswith("```py"):
        body = body[len("```py"):].lstrip("\r\n")
    elif body.startswith("```"):
        body = body[len("```"):].lstrip("\r\n")
    if body.endswith("```"):
        body = body[:-3].rstrip()

    answer_text = f"{body}\n```{eos_token}"
    return prompt_text, answer_text


def encode_completion_only(
    messages: list[dict[str, str]],
    tokenizer: Any,
    max_seq_length: int,
) -> Optional[dict[str, Any]]:
    """
    Pre-tokenize an example so cross-entropy loss is computed ONLY on the final
    assistant completion plus its EOS stop token.

    - Instruct models (with `chat_template`): uses `apply_chat_template`.
    - Base models (no `chat_template`, e.g. `deepseek-coder-6.7b-base`): uses
      `format_base_model_pair` with BOS prefix, open ```python fence, and EOS suffix.

    Returns None if the sequence exceeds `max_seq_length` so EOS is never clipped.
    """
    if not messages or messages[-1].get("role") != "assistant":
        return None

    prompt_messages = messages[:-1]
    answer_content = str(messages[-1].get("content") or "").rstrip()
    if not answer_content:
        return None

    eos_token = tokenizer.eos_token or ""
    bos_token = getattr(tokenizer, "bos_token", None) or ""

    if getattr(tokenizer, "chat_template", None):
        prompt_text = tokenizer.apply_chat_template(
            prompt_messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        answer_text = answer_content + eos_token
    else:
        user_text = "\n\n".join(str(m.get("content") or "") for m in prompt_messages)
        prompt_text, answer_text = format_base_model_pair(
            user_content=user_text,
            assistant_content=answer_content,
            bos_token=bos_token,
            eos_token=eos_token,
        )

    prompt_ids = tokenizer(prompt_text, add_special_tokens=False).input_ids
    answer_ids = tokenizer(answer_text, add_special_tokens=False).input_ids
    if not prompt_ids or not answer_ids:
        return None

    input_ids = prompt_ids + answer_ids
    if len(input_ids) > max_seq_length:
        return None

    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": ([-100] * len(prompt_ids)) + answer_ids,
        "prompt_tokens": len(prompt_ids),
        "answer_tokens": len(answer_ids),
    }


def verify_encoded_samples(
    encoded_rows: list[dict[str, Any]],
    tokenizer: Any,
    samples_per_source: int = 3,
) -> dict[str, int]:
    """
    Assert exact completion-only masking and unmasked EOS token before training.
    Returns total unmasked completion tokens per source.
    """
    if not encoded_rows:
        raise RuntimeError("Encoded training dataset is empty after length filtering.")

    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id
    if eos_id is not None and pad_id is not None and eos_id == pad_id:
        raise RuntimeError(
            f"pad_token_id ({pad_id}) equals eos_token_id ({eos_id}). "
            "Call configure_tokenizer_pad_token() so EOS keeps gradient signal."
        )

    by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    loss_tokens_by_source: dict[str, int] = defaultdict(int)
    for row in encoded_rows:
        src = str(row.get("source") or "unknown")
        by_source[src].append(row)
        loss_tokens_by_source[src] += int(row["answer_tokens"])

    print("\n=== Pre-flight Completion-Only Label Check ===")
    for src, rows in sorted(by_source.items()):
        print(f"\nSource: {src} (rows={len(rows)}, loss_tokens={loss_tokens_by_source[src]:,})")
        for idx, row in enumerate(rows[:samples_per_source]):
            labels = row["labels"]
            input_ids = row["input_ids"]
            masked_count = sum(1 for x in labels if x == -100)
            unmasked_ids = [x for x in labels if x != -100]
            if masked_count == 0:
                raise RuntimeError(f"Prompt masking failed for {src} sample {idx}: 0 masked tokens.")
            if not unmasked_ids:
                raise RuntimeError(f"Completion masking failed for {src} sample {idx}: 0 loss tokens.")
            if eos_id is not None and unmasked_ids[-1] != eos_id:
                raise RuntimeError(
                    f"EOS token ({eos_id}) is not the final unmasked label for {src} sample {idx} "
                    f"(got {unmasked_ids[-1]})."
                )
            if len(labels) != len(input_ids):
                raise RuntimeError("labels and input_ids length mismatch.")
            preview = tokenizer.decode(unmasked_ids[:60], skip_special_tokens=False)
            tail = tokenizer.decode(unmasked_ids[-15:], skip_special_tokens=False)
            print(
                f"  [{idx}] masked_prompt={masked_count} tok, unmasked_answer={len(unmasked_ids)} tok | "
                f"start={preview[:90]!r} ... end={tail!r}"
            )
    return dict(loss_tokens_by_source)


def find_latest_checkpoint(output_dir: Path) -> Optional[str]:
    """Return path to the latest checkpoint-* subdirectory if present."""
    if not output_dir.exists():
        return None
    ckpts = []
    for p in output_dir.iterdir():
        if p.is_dir() and p.name.startswith("checkpoint-"):
            try:
                step = int(p.name.split("-", 1)[1])
                ckpts.append((step, p))
            except ValueError:
                continue
    if not ckpts:
        return None
    ckpts.sort(key=lambda item: item[0])
    return str(ckpts[-1][1])


def verify_nonzero_lora_updates(model: Any) -> float:
    """Confirm at least one lora_B matrix moved away from zero during training."""
    max_norm = 0.0
    lora_b_count = 0
    for name, param in model.named_parameters():
        if "lora_B" in name:
            lora_b_count += 1
            norm = float(param.detach().float().norm().item())
            if norm > max_norm:
                max_norm = norm
    if lora_b_count == 0:
        raise RuntimeError("No lora_B parameters found on model.")
    if max_norm == 0.0 or not math.isfinite(max_norm):
        raise RuntimeError(f"Invalid lora_B weight norm after training: {max_norm}")
    return max_norm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train DeepSeek-Coder-6.7B (or Qwen2.5-Coder) with completion-only LoRA/QLoRA SFT."
    )
    parser.add_argument("--data-dir", type=Path, required=True, help="Directory with train.jsonl and validation.jsonl")
    parser.add_argument("--output-dir", type=Path, required=True, help="Base output directory (smoke/full subdirs created)")
    parser.add_argument(
        "--profile",
        choices=["auto", "colab_t4", "colab_l4", "a100_40gb", "a100_80gb"],
        default="auto",
    )
    parser.add_argument("--model", type=str, default=None, help=f"Override HF model ID (default: {DEFAULT_BASE_MODEL})")
    parser.add_argument("--model-revision", type=str, default=None, help="Optional pinned HF commit SHA")
    parser.add_argument("--load-in-4bit", action="store_true", help="Force 4-bit NF4 QLoRA")
    parser.add_argument("--no-4bit", action="store_true", help="Force bf16/fp16 LoRA without 4-bit quantization")
    parser.add_argument("--max-seq-length", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--lora-r", type=int, default=None)
    parser.add_argument("--lora-alpha", type=int, default=None)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--eval-steps", type=int, default=100)
    parser.add_argument("--save-steps", type=int, default=100)
    parser.add_argument("--smoke", action="store_true", help="Run a real 30-step smoke test with assertions")
    parser.add_argument("--smoke-steps", type=int, default=30)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        DataCollatorForSeq2Seq,
    )
    from trl import SFTConfig, SFTTrainer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required. Run on Google Colab GPU or Azure ML GPU.")

    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    use_bf16 = torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
    use_tf32 = torch.cuda.get_device_capability()[0] >= 8

    profile_name = detect_gpu_profile(vram_gb) if args.profile == "auto" else args.profile
    cfg = dict(PROFILES[profile_name])

    model_id = args.model or cfg["model"]
    # If caller overrides to a 14B model on <= 45 GB VRAM, default to 4-bit unless --no-4bit was set.
    default_4bit = cfg["load_in_4bit"] or ("14b" in model_id.lower() and vram_gb < 70)
    load_in_4bit = True if args.load_in_4bit else (False if args.no_4bit else default_4bit)
    max_seq_length = args.max_seq_length or cfg["max_seq_length"]
    batch_size = args.batch_size or cfg["per_device_train_batch_size"]
    grad_accum = args.grad_accum or cfg["gradient_accumulation_steps"]
    lora_r = args.lora_r or cfg["lora_r"]
    lora_alpha = args.lora_alpha or cfg["lora_alpha"]
    default_lr = 5e-5 if "instruct" in model_id.lower() else cfg["learning_rate"]
    learning_rate = args.lr or default_lr

    run_dir = args.output_dir / ("smoke" if args.smoke else "full")
    run_dir.mkdir(parents=True, exist_ok=True)
    hf_token = os.getenv("HF_TOKEN")

    print("=" * 60)
    print(f"GPU: {gpu_name} ({vram_gb:.1f} GB VRAM) -> profile={profile_name}")
    print(f"Model: {model_id} | 4-bit QLoRA: {load_in_4bit} | dtype: {compute_dtype}")
    print(f"LoRA r={lora_r}, alpha={lora_alpha} | lr={learning_rate} | max_seq={max_seq_length}")
    print(f"Batch: {batch_size} x {grad_accum} = {batch_size * grad_accum} | smoke={args.smoke}")
    print(f"Run dir: {run_dir}")
    print("=" * 60)

    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        revision=args.model_revision,
        token=hf_token,
        trust_remote_code=True,
    )
    pad_tok = configure_tokenizer_pad_token(tokenizer)
    tokenizer.padding_side = "right"
    print(
        f"Tokenizer: pad_token={pad_tok!r} (id={tokenizer.pad_token_id}), "
        f"eos_token={tokenizer.eos_token!r} (id={tokenizer.eos_token_id}), "
        f"has_chat_template={bool(getattr(tokenizer, 'chat_template', None))}"
    )

    def load_and_encode(jsonl_path: Path) -> tuple[list[dict[str, Any]], int]:
        raw_rows = [json.loads(line) for line in jsonl_path.read_text().splitlines() if line.strip()]
        encoded = []
        for row in raw_rows:
            item = encode_completion_only(row["messages"], tokenizer, max_seq_length)
            if item is not None:
                item["source"] = row.get("source", "unknown")
                encoded.append(item)
        return encoded, len(raw_rows)

    train_encoded, train_raw_n = load_and_encode(args.data_dir / "train.jsonl")
    val_encoded, val_raw_n = load_and_encode(args.data_dir / "validation.jsonl")
    print(f"Length filter (<= {max_seq_length} tokens): train {len(train_encoded)}/{train_raw_n}, val {len(val_encoded)}/{val_raw_n}")

    loss_tokens_by_source = verify_encoded_samples(train_encoded, tokenizer, samples_per_source=3)
    total_loss_toks = sum(loss_tokens_by_source.values()) or 1
    loss_share = {k: round(v / total_loss_toks, 4) for k, v in loss_tokens_by_source.items()}
    print("Completion loss-token share by source:", loss_share)

    def to_hf_dataset(rows: list[dict[str, Any]]) -> Dataset:
        return Dataset.from_list([
            {
                "input_ids": r["input_ids"],
                "attention_mask": r["attention_mask"],
                "labels": r["labels"],
            }
            for r in rows
        ])

    train_ds = to_hf_dataset(train_encoded)
    val_ds = to_hf_dataset(val_encoded[:200] if args.smoke else val_encoded)

    model_kwargs: dict[str, Any] = {
        "torch_dtype": compute_dtype,
        "device_map": "auto",
        "revision": args.model_revision,
        "token": hf_token,
        "trust_remote_code": True,
    }
    if load_in_4bit:
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
        )

    model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)
    if len(tokenizer) > model.get_input_embeddings().weight.shape[0]:
        model.resize_token_embeddings(len(tokenizer))

    if load_in_4bit:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    else:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    model.config.pad_token_id = tokenizer.pad_token_id

    peft_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        label_pad_token_id=-100,
        pad_to_multiple_of=8,
    )

    if args.smoke:
        sft_kwargs = {
            "max_steps": args.smoke_steps,
            "warmup_steps": max(3, args.smoke_steps // 10),
            "eval_steps": max(10, args.smoke_steps // 3),
            "save_steps": max(15, args.smoke_steps // 2),
            "logging_steps": 1,
        }
    else:
        sft_kwargs = {
            "num_train_epochs": args.epochs,
            "warmup_ratio": 0.05,
            "eval_steps": args.eval_steps,
            "save_steps": args.save_steps,
            "logging_steps": 10,
        }

    training_args = SFTConfig(
        output_dir=str(run_dir),
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=learning_rate,
        lr_scheduler_type="cosine",
        weight_decay=0.01,
        max_grad_norm=1.0,
        optim="paged_adamw_8bit" if load_in_4bit else "adamw_torch_fused",
        bf16=use_bf16,
        fp16=not use_bf16,
        tf32=use_tf32,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        group_by_length=True,
        eval_strategy="steps",
        save_strategy="steps",
        save_total_limit=None,
        report_to="none",
        seed=args.seed,
        dataset_kwargs={"skip_prepare_dataset": True},
        remove_unused_columns=False,
        **sft_kwargs,
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        data_collator=collator,
    )

    resume_ckpt = find_latest_checkpoint(run_dir) if (args.resume and not args.smoke) else None
    if resume_ckpt:
        print(f"Resuming from checkpoint: {resume_ckpt}")

    start_time = time.time()
    torch.cuda.reset_peak_memory_stats()
    train_output = trainer.train(resume_from_checkpoint=resume_ckpt)
    elapsed_sec = time.time() - start_time
    peak_vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)

    final_loss = float(train_output.training_loss)
    if not math.isfinite(final_loss):
        raise RuntimeError(f"Non-finite training loss: {final_loss}")

    max_lora_b_norm = verify_nonzero_lora_updates(trainer.model)
    eval_metrics = trainer.evaluate()
    eval_loss = float(eval_metrics.get("eval_loss", float("nan")))
    if not math.isfinite(eval_loss):
        raise RuntimeError(f"Non-finite validation loss: {eval_loss}")

    adapter_dir = run_dir / "adapter-final"
    trainer.save_model(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    run_summary = {
        "profile": profile_name,
        "gpu_name": gpu_name,
        "vram_total_gb": round(vram_gb, 2),
        "peak_vram_gb": round(peak_vram_gb, 2),
        "model_id": model_id,
        "model_revision": args.model_revision,
        "load_in_4bit": load_in_4bit,
        "compute_dtype": str(compute_dtype),
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "learning_rate": learning_rate,
        "max_seq_length": max_seq_length,
        "effective_batch_size": batch_size * grad_accum,
        "smoke": args.smoke,
        "global_step": int(trainer.state.global_step),
        "train_examples": len(train_ds),
        "val_examples": len(val_ds),
        "loss_tokens_by_source": loss_tokens_by_source,
        "loss_token_share_by_source": loss_share,
        "final_train_loss": round(final_loss, 5),
        "final_eval_loss": round(eval_loss, 5),
        "max_lora_b_norm": round(max_lora_b_norm, 6),
        "training_minutes": round(elapsed_sec / 60.0, 2),
        "adapter_dir": str(adapter_dir),
    }
    (run_dir / "run_summary.json").write_text(json.dumps(run_summary, indent=2))
    print("\n=== Training Complete ===")
    print(json.dumps(run_summary, indent=2))


if __name__ == "__main__":
    main()
