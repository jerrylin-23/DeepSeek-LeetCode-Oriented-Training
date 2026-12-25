#!/usr/bin/env python3
"""CLI entry point for Question Gauntlet benchmark (Ollama and Colab/Azure HF GPU)."""

import argparse
import os
from pathlib import Path

import config
from src.benchmark import run_benchmark
from src.dataset import load_benchmark_split
from src.executor import verify_harness
from src.reporter import generate_report, render_report


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark LLMs on Question Gauntlet using Ollama or Hugging Face GPU (Colab/Azure)"
    )

    parser.add_argument(
        "--backend",
        choices=["ollama", "hf"],
        default="ollama",
        help="Inference backend: 'ollama' (local) or 'hf' (GPU on Colab/Azure)",
    )
    parser.add_argument(
        "--model", "-m",
        type=str,
        help="Model name or Hugging Face repo ID (e.g. deepseek-ai/deepseek-coder-6.7b-base)",
    )
    parser.add_argument(
        "--adapter-path",
        type=str,
        default=None,
        help="Optional PEFT/LoRA adapter directory (for --backend hf)",
    )
    parser.add_argument(
        "--compare-base",
        action="store_true",
        help="With --backend hf and --adapter-path, benchmark base and adapter in one GPU load",
    )
    parser.add_argument(
        "--load-in-4bit",
        action="store_true",
        help="Force 4-bit NF4 loading on HF backend (auto-enabled on small GPUs if omitted)",
    )
    parser.add_argument(
        "--no-4bit",
        action="store_true",
        help="Disable 4-bit quantization on HF backend (use bf16/fp16)",
    )
    parser.add_argument(
        "--plan-mode",
        action="store_true",
        help="Evaluate using concise plan-then-code prompting mode",
    )
    parser.add_argument(
        "--split",
        choices=["legacy", "dev", "test"],
        default="legacy",
        help="Benchmark split: legacy (results/problem_set.json), dev (train >= 2024), test (official test)",
    )
    parser.add_argument(
        "--problem-set",
        type=Path,
        default=None,
        help="Explicit frozen problem_set.json path for --split legacy",
    )
    parser.add_argument(
        "--problems", "-n",
        type=int,
        default=None,
        help="Optional cap on number of problems (useful for smoke tests)",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=1,
        help="Number of samples per problem for pass@k (default: 1 greedy)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature (use 0.0 for pass@1 greedy, 0.6 for pass@k)",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=2048,
        help="Maximum generated tokens per solution",
    )
    parser.add_argument(
        "--output", "-o",
        type=Path,
        default=Path("results"),
        help="Output directory for run JSON and markdown report",
    )
    parser.add_argument(
        "--no-code",
        action="store_true",
        help="Do not store generated code in the output JSON",
    )
    parser.add_argument(
        "--verify-harness",
        action="store_true",
        help="Run official tests against reference completions to verify harness integrity and exit",
    )
    parser.add_argument(
        "--report-from",
        type=Path,
        default=None,
        help="Only generate a markdown report from an existing run JSON file",
    )

    args = parser.parse_args()

    if args.verify_harness:
        problems = load_benchmark_split(
            split=args.split,
            problem_set_path=args.problem_set,
            max_problems=args.problems,
        )
        passed, failures = verify_harness(problems)
        print(f"Harness verification ({args.split}): {passed}/{len(problems)} reference solutions passed")
        for pid, err in failures:
            print(f"  FAIL {pid}: {err}")
        return 0 if not failures else 1

    if args.report_from:
        if not args.report_from.exists():
            print(f"Error: results file not found: {args.report_from}")
            return 1
        report_path = args.report_from.with_suffix(".md")
        print(generate_report(args.report_from, report_path))
        return 0

    models = None
    if args.model:
        models = [config.MODELS.get(args.model, args.model)]
    elif args.backend == "hf":
        models = ["deepseek-ai/deepseek-coder-6.7b-base"]

    load_4bit = True if args.load_in_4bit else (False if args.no_4bit else None)
    temperature = args.temperature if (args.k == 1 or args.temperature > 0) else 0.6

    try:
        results, run_file = run_benchmark(
            num_problems=args.problems,
            models=models,
            output_dir=args.output,
            save_code=not args.no_code,
            backend=args.backend,
            split=args.split,
            problem_set_path=args.problem_set,
            adapter_path=args.adapter_path,
            compare_base=args.compare_base,
            load_in_4bit=load_4bit,
            plan_mode=args.plan_mode,
            num_samples=args.k,
            temperature=temperature,
            max_new_tokens=args.max_new_tokens,
            hf_token=os.getenv("HF_TOKEN"),
        )
    except ConnectionError as e:
        print(f"Error: {e}")
        return 1

    report_path = run_file.with_suffix(".md")
    report = render_report([vars(row) for row in results], run_file, report_path)
    print(report)
    passed = sum(1 for r in results if r.passed)
    print(f"Total passed across all rows: {passed}/{len(results)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
