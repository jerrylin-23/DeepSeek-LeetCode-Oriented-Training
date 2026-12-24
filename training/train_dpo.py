#!/usr/bin/env python3
"""
Stage 2 Post-Training:
1. `--mode build-pairs`: Sample K=8 solutions per pre-2024 training problem from the
   SFT (or base) model, execute official unit tests, prioritize Medium/Hard frontier
   problems (1..6 passes out of 8), and write BOTH:
   - `rft_verified.jsonl`: up to 2 distinct passing solutions per problem (for verified RFT SFT)
   - `dpo_pairs.jsonl`: (prompt, chosen=pass, rejected=runnable wrong answer) pairs for DPO
2. `--mode train-dpo`: Merge the SFT adapter into the base model FIRST (so TRL uses the
   SFT model as the reference policy, not the raw base model), attach a fresh LoRA, and
   run RPO-regularized DPO (`beta=0.1`, `rpo_alpha=1.0`, `lr=5e-6`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
from pathlib import Path
from typing import Optional


def build_pairs(args: argparse.Namespace) -> None:
    from tqdm import tqdm
    from src.dataset import load_leetcode_dataset
    from src.executor import execute_code
    from src.hf_client import HFClient
    from src.ollama_client import build_leetcode_prompt

    all_problems = load_leetcode_dataset(split="train")
    excluded: set[str] = set()
    if args.benchmark_ids and args.benchmark_ids.exists():
        excluded = set(json.loads(args.benchmark_ids.read_text()))

    # Strictly pre-2024 train problems excluding legacy Question Gauntlet IDs.
    candidates = [
        p for p in all_problems
        if p.estimated_date
        and p.estimated_date < "2024-01-01"
        and p.id not in excluded
        and p.has_official_tests()
    ]
    if args.difficulties:
        allowed = {d.lower() for d in args.difficulties}
        candidates = [p for p in candidates if p.difficulty.lower() in allowed]

    rng = random.Random(args.seed)
    rng.shuffle(candidates)
    if args.max_problems:
        candidates = candidates[: args.max_problems]

    print(f"Sampling {args.num_samples} solutions across {len(candidates)} pre-2024 training problems...")
    client = HFClient(
        model_id=args.model,
        adapter_path=args.sft_adapter,
        load_in_4bit=True if args.load_in_4bit else (False if args.no_4bit else None),
        token=os.getenv("HF_TOKEN"),
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rft_path = args.output_dir / "rft_verified.jsonl"
    dpo_path = args.output_dir / "dpo_pairs.jsonl"

    rft_rows: list[dict] = []
    dpo_rows: list[dict] = []
    stats = {"problems_seen": 0, "frontier_problems": 0, "all_pass": 0, "all_fail": 0}

    for problem in tqdm(candidates, desc="Generating verified pairs"):
        stats["problems_seen"] += 1
        samples, _, _ = client.generate_samples(
            problem_description=problem.description,
            starter_code=problem.starter_code,
            num_samples=args.num_samples,
            temperature=args.temperature,
            top_p=0.95,
            max_new_tokens=2048,
            entry_point=problem.entry_point,
            use_adapter=bool(args.sft_adapter),
        )

        passing: list[str] = []
        wrong_answer: list[str] = []
        other_fail: list[str] = []
        seen_hashes: set[str] = set()

        for code in samples:
            cleaned = code.strip()
            if len(cleaned) < 20:
                continue
            digest = hashlib.sha256(cleaned.encode()).hexdigest()
            if digest in seen_hashes:
                continue
            seen_hashes.add(digest)

            res = execute_code(
                code=cleaned,
                test_cases=problem.test_cases,
                starter_code=problem.starter_code,
                timeout=10,
                problem_prompt=problem.prompt,
                test_code=problem.test,
                entry_point=problem.entry_point,
            )
            if res.passed:
                passing.append(cleaned)
            elif res.error_type == "assertion_error":
                wrong_answer.append(cleaned)
            else:
                other_fail.append(cleaned)

        n_pass = len(passing)
        if n_pass == 0:
            stats["all_fail"] += 1
            continue
        if not wrong_answer and not other_fail:
            stats["all_pass"] += 1
        else:
            stats["frontier_problems"] += 1

        prompt = build_leetcode_prompt(problem.description, problem.starter_code)

        # Keep up to 2 distinct passing solutions for verified model-generated SFT (RFT).
        for sol in passing[:2]:
            rft_rows.append({
                "messages": [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": f"```python\n{sol}\n```"},
                ],
                "problem_id": problem.id,
                "difficulty": problem.difficulty.upper(),
                "source": "rft_leetcode_pre2024",
                "frontier": bool(wrong_answer or other_fail),
            })

        # Prefer runnable wrong-answer failures (logic/off-by-one/wrong-pattern errors).
        rejected_pool = wrong_answer + other_fail
        if rejected_pool:
            for chosen_sol, rejected_sol in zip(passing[:2], rejected_pool[:2]):
                dpo_rows.append({
                    "prompt": [{"role": "user", "content": prompt}],
                    "chosen": [{"role": "assistant", "content": f"```python\n{chosen_sol}\n```"}],
                    "rejected": [{"role": "assistant", "content": f"```python\n{rejected_sol}\n```"}],
                    "problem_id": problem.id,
                    "difficulty": problem.difficulty.upper(),
                    "rejected_is_wrong_answer": rejected_sol in wrong_answer,
                })

    with rft_path.open("w") as f:
        for row in rft_rows:
            f.write(json.dumps(row) + "\n")
    with dpo_path.open("w") as f:
        for row in dpo_rows:
            f.write(json.dumps(row) + "\n")

    summary = {**stats, "rft_rows": len(rft_rows), "dpo_pairs": len(dpo_rows)}
    (args.output_dir / "pair_generation_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def train_dpo(args: argparse.Namespace) -> None:
    import torch
    from datasets import Dataset
    from peft import LoraConfig, PeftModel, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import DPOConfig, DPOTrainer

    from training.train_sft import configure_tokenizer_pad_token, format_base_model_pair

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for DPO training.")

    hf_token = os.getenv("HF_TOKEN")
    use_bf16 = torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    is_14b = "14b" in args.model.lower()
    load_in_4bit = True if args.load_in_4bit else (False if args.no_4bit else (vram_gb < 70 if is_14b else vram_gb < 35))

    # IMPORTANT: Merge SFT adapter first so DPO uses the SFT model as the reference policy.
    base_source = args.merged_sft_model
    if not base_source:
        if not args.sft_adapter:
            raise ValueError("Provide either --merged-sft-model or --sft-adapter to merge before DPO.")
        merged_dir = args.output_dir / "merged_sft_reference"
        if not merged_dir.exists():
            print(f"Merging SFT adapter {args.sft_adapter} into {args.model} on CPU before DPO...")
            base = AutoModelForCausalLM.from_pretrained(
                args.model,
                torch_dtype=compute_dtype,
                device_map="cpu",
                low_cpu_mem_usage=True,
                token=hf_token,
                trust_remote_code=True,
            )
            merged = PeftModel.from_pretrained(base, args.sft_adapter).merge_and_unload()
            merged_dir.mkdir(parents=True, exist_ok=True)
            merged.save_pretrained(str(merged_dir), safe_serialization=True)
            tok = AutoTokenizer.from_pretrained(args.sft_adapter, token=hf_token, trust_remote_code=True)
            tok.save_pretrained(str(merged_dir))
            del merged, base
        base_source = str(merged_dir)

    tokenizer = AutoTokenizer.from_pretrained(base_source, token=hf_token, trust_remote_code=True)
    configure_tokenizer_pad_token(tokenizer)
    tokenizer.padding_side = "right"

    model_kwargs = {
        "torch_dtype": compute_dtype,
        "device_map": "auto",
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

    model = AutoModelForCausalLM.from_pretrained(base_source, **model_kwargs)
    if load_in_4bit:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    else:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False

    rows = [json.loads(line) for line in args.pairs_file.read_text().splitlines() if line.strip()]
    if not rows:
        raise RuntimeError(f"No DPO pairs found in {args.pairs_file}")

    # For base models without a chat template (e.g. deepseek-coder-6.7b-base), flatten to exact strings.
    if not getattr(tokenizer, "chat_template", None):
        bos = getattr(tokenizer, "bos_token", None) or ""
        eos = tokenizer.eos_token or ""
        converted = []
        for row in rows:
            u = row["prompt"][0]["content"] if isinstance(row["prompt"], list) else str(row["prompt"])
            c = row["chosen"][0]["content"] if isinstance(row["chosen"], list) else str(row["chosen"])
            r = row["rejected"][0]["content"] if isinstance(row["rejected"], list) else str(row["rejected"])
            p_str, c_str = format_base_model_pair(u, c, bos_token=bos, eos_token=eos)
            _, r_str = format_base_model_pair(u, r, bos_token=bos, eos_token=eos)
            converted.append({"prompt": p_str, "chosen": c_str, "rejected": r_str})
        rows = converted

    rng = random.Random(args.seed)
    rng.shuffle(rows)
    val_n = min(200, max(10, len(rows) // 10))
    val_ds = Dataset.from_list(rows[:val_n])
    train_ds = Dataset.from_list(rows[val_n:])

    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )

    dpo_dir = args.output_dir / "dpo_adapter"
    dpo_args = DPOConfig(
        output_dir=str(dpo_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        beta=args.beta,
        rpo_alpha=args.rpo_alpha,
        warmup_ratio=0.1,
        lr_scheduler_type="cosine",
        bf16=use_bf16,
        fp16=not use_bf16,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        max_length=args.max_seq_length,
        max_prompt_length=args.max_seq_length // 2,
        eval_strategy="steps",
        eval_steps=50,
        save_steps=50,
        logging_steps=5,
        report_to="none",
        seed=args.seed,
    )

    trainer = DPOTrainer(
        model=model,
        ref_model=None,  # PEFT disables the new DPO adapter to recover the merged SFT reference.
        args=dpo_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        peft_config=peft_config,
    )
    trainer.train()
    final_dir = dpo_dir / "adapter-final"
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    print(f"Saved DPO adapter to {final_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 2 RFT pair builder and RPO-DPO trainer.")
    parser.add_argument("--mode", choices=["build-pairs", "train-dpo"], required=True)
    parser.add_argument("--model", type=str, default="deepseek-ai/deepseek-coder-6.7b-base")
    parser.add_argument("--sft-adapter", type=str, default=None)
    parser.add_argument("--merged-sft-model", type=str, default=None)
    parser.add_argument("--pairs-file", type=Path, default=None)
    parser.add_argument("--benchmark-ids", type=Path, default=Path("results/problem_set.json"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--difficulties", nargs="*", default=["Medium", "Hard"])
    parser.add_argument("--max-problems", type=int, default=600)
    parser.add_argument("--num-samples", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--no-4bit", action="store_true")
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--rpo-alpha", type=float, default=1.0)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--max-seq-length", type=int, default=3072)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "build-pairs":
        build_pairs(args)
    else:
        if not args.pairs_file:
            raise ValueError("--pairs-file is required for --mode train-dpo")
        train_dpo(args)


if __name__ == "__main__":
    main()
