"""Merge the local DeepSeek LoRA adapter for GGUF conversion."""

import os
from pathlib import Path

from training.merge_adapter import merge_adapter

BASE_MODEL = "deepseek-ai/deepseek-coder-6.7b-base"
ADAPTER_PATH = "./deepseek-leetcode-final"
OUTPUT_PATH = "./merged_model"


if __name__ == "__main__":
    import torch

    merge_adapter(BASE_MODEL, ADAPTER_PATH, Path(OUTPUT_PATH), torch.float16, os.getenv("HF_TOKEN"))
    print(f"python llama_cpp/convert_hf_to_gguf.py {OUTPUT_PATH} --outfile deepseek-leetcode.gguf --outtype f16")
