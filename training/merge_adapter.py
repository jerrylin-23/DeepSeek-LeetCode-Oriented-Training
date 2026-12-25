#!/usr/bin/env python3
"""Merge a PEFT LoRA adapter into a base model (needed for BigCodeBench-Hard, DPO, or GGUF)."""

from __future__ import annotations

import argparse
import os
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge LoRA adapter into base model weights.")
    parser.add_argument("--base-model", type=str, required=True, help="HF base model repo or local path")
    parser.add_argument("--adapter-path", type=Path, required=True, help="Path to saved LoRA adapter")
    parser.add_argument("--output-dir", type=Path, required=True, help="Destination directory for merged model")
    parser.add_argument("--dtype", choices=["bf16", "fp16"], default="bf16")
    parser.add_argument("--push-to-hub", type=str, default=None, help="Optional HF repo ID to upload merged model")
    return parser.parse_args()


def merge_adapter(base_model: str, adapter_path: str, output_dir: Path, dtype, token: str | None):
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"Loading base model {base_model} on CPU ({dtype})...")
    base = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=dtype,
        device_map="cpu",
        low_cpu_mem_usage=True,
        token=token,
        trust_remote_code=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(adapter_path, token=token, trust_remote_code=True)

    print(f"Merging adapter from {adapter_path}...")
    merged = PeftModel.from_pretrained(base, adapter_path).merge_and_unload()

    output_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(output_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(output_dir))
    print(f"Saved merged model to {output_dir}")

    return merged, tokenizer


def main() -> None:
    args = parse_args()
    import torch

    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16
    token = os.getenv("HF_TOKEN")
    merged, tokenizer = merge_adapter(args.base_model, str(args.adapter_path), args.output_dir, dtype, token)
    if args.push_to_hub:
        print(f"Uploading merged model to Hugging Face: {args.push_to_hub}...")
        merged.push_to_hub(args.push_to_hub, token=token)
        tokenizer.push_to_hub(args.push_to_hub, token=token)
        print("Upload complete.")


if __name__ == "__main__":
    main()
