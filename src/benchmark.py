"""Main benchmark orchestrator supporting Ollama and Colab/Azure Hugging Face GPUs."""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **kwargs):
        return iterable

import config
from src.dataset import Problem, load_benchmark_split
from src.executor import execute_code
from src.ollama_client import OllamaClient, ensure_models_available, prompt_template_hash


@dataclass
class BenchmarkResult:
    """Result for a single problem-model evaluation."""

    problem_id: str
    problem_title: str
    difficulty: str
    model: str
    passed: bool
    total_tests: int
    passed_tests: int
    api_time: float
    execution_time: float
    error: Optional[str] = None
    error_type: Optional[str] = None
    infra_error: bool = False
    stop_reason: Optional[str] = None
    generated_tokens: Optional[int] = None
    num_samples: int = 1
    samples_passed: int = 0
    question_id: Optional[int] = None
    estimated_date: Optional[str] = None
    generated_code: Optional[str] = None


def unbiased_pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased estimator of pass@k from Chen et al. (Codex)."""
    if n < k or k <= 0:
        return 1.0 if c > 0 else 0.0
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def _safe_slug(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", name).strip("_")[:64]


def run_benchmark(
    num_problems: Optional[int] = None,
    models: Optional[list[str]] = None,
    output_dir: Path = Path("results"),
    save_code: bool = True,
    backend: str = "ollama",
    split: str = "legacy",
    problem_set_path: Optional[Path] = None,
    adapter_path: Optional[str] = None,
    compare_base: bool = False,
    load_in_4bit: Optional[bool] = None,
    plan_mode: bool = False,
    num_samples: int = 1,
    temperature: float = 0.0,
    max_new_tokens: int = 2048,
    hf_token: Optional[str] = None,
) -> tuple[list[BenchmarkResult], Path]:
    """
    Run the benchmark on a frozen split (`legacy`, `dev`, or `test`) using either
    local Ollama or direct Hugging Face GPU (`hf`, ideal for Google Colab / Azure).

    Returns `(results, saved_results_path)`.
    """
    if models is None:
        models = list(config.MODELS.values())

    print("=" * 60)
    print("Question Gauntlet Benchmark")
    print("=" * 60)

    problems = load_benchmark_split(
        split=split,
        problem_set_path=problem_set_path,
        max_problems=num_problems,
    )
    print(f"Loaded {len(problems)} problems for split='{split}'")

    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    p_hash = prompt_template_hash()

    run_specs: list[tuple[str, object, bool]] = []
    if backend == "hf":
        from src.hf_client import HFClient

        base_model_id = models[0]
        client = HFClient(
            model_id=base_model_id,
            adapter_path=adapter_path,
            load_in_4bit=load_in_4bit,
            token=hf_token,
            plan_mode=plan_mode,
        )
        if adapter_path and compare_base:
            run_specs.append((f"{base_model_id} [base]", client, False))
            run_specs.append((f"{base_model_id} [adapter:{Path(adapter_path).name}]", client, True))
        elif adapter_path:
            run_specs.append((f"{base_model_id} [adapter:{Path(adapter_path).name}]", client, True))
        else:
            run_specs.append((f"{base_model_id} [base]", client, False))
    elif backend == "ollama":
        client = OllamaClient()
        ensure_models_available(models, client)
        for model_name in models:
            run_specs.append((model_name, client, False))
    else:
        raise ValueError(f"Unsupported backend '{backend}'. Choose 'ollama' or 'hf'.")

    primary_label = _safe_slug(run_specs[-1][0])
    run_file = output_dir / f"run_{primary_label}_{split}_k{num_samples}_{p_hash}_{timestamp}.json"

    metadata = {
        "timestamp": datetime.now().isoformat(),
        "backend": backend,
        "split": split,
        "problem_set": str(problem_set_path) if problem_set_path else ("results/problem_set.json" if split == "legacy" else split),
        "problem_count": len(problems),
        "models": [label for label, _, _ in run_specs],
        "adapter_path": str(adapter_path) if adapter_path else None,
        "prompt_hash": p_hash,
        "num_samples": num_samples,
        "temperature": temperature,
        "max_new_tokens": max_new_tokens,
        "plan_mode": plan_mode,
    }

    results: list[BenchmarkResult] = []
    print(f"Running {len(run_specs)} model configuration(s) -> {run_file}")

    for problem in tqdm(problems, desc=f"Benchmark ({split})"):
        for model_label, client_obj, use_adapter in run_specs:
            result = benchmark_single(
                client=client_obj,
                problem=problem,
                model_label=model_label,
                backend=backend,
                use_adapter=use_adapter,
                save_code=save_code,
                num_samples=num_samples,
                temperature=temperature,
                max_new_tokens=max_new_tokens,
            )
            results.append(result)
            _save_results(results, run_file, metadata)

    print(f"Benchmark complete. Saved results to {run_file}")
    return results, run_file


def benchmark_single(
    client,
    problem: Problem,
    model_label: str,
    backend: str = "ollama",
    use_adapter: bool = True,
    save_code: bool = True,
    num_samples: int = 1,
    temperature: float = 0.0,
    max_new_tokens: int = 2048,
) -> BenchmarkResult:
    """Benchmark a single problem with one model configuration."""
    try:
        if backend == "hf":
            samples, api_time, meta = client.generate_samples(
                problem_description=problem.description,
                starter_code=problem.starter_code,
                num_samples=num_samples,
                temperature=temperature,
                max_new_tokens=max_new_tokens,
                entry_point=problem.entry_point,
                use_adapter=use_adapter,
            )
        else:
            samples = []
            api_time = 0.0
            meta = {}
            for _ in range(num_samples):
                code, dt = client.generate_solution(
                    problem_description=problem.description,
                    starter_code=problem.starter_code,
                    model=model_label,
                    temperature=temperature,
                    max_new_tokens=max_new_tokens,
                    entry_point=problem.entry_point,
                )
                samples.append(code)
                api_time += dt
                meta = getattr(client, "last_meta", {})

        if not any(s.strip() for s in samples):
            return BenchmarkResult(
                problem_id=problem.id,
                problem_title=problem.title,
                difficulty=problem.difficulty,
                model=model_label,
                passed=False,
                total_tests=len(problem.test_cases) or 1,
                passed_tests=0,
                api_time=api_time,
                execution_time=0.0,
                error="No code generated",
                error_type="no_code",
                stop_reason=meta.get("stop_reason"),
                generated_tokens=meta.get("generated_tokens"),
                num_samples=num_samples,
                samples_passed=0,
                question_id=problem.question_id,
                estimated_date=problem.estimated_date,
                generated_code="" if save_code else None,
            )

        samples_passed = 0
        total_exec_time = 0.0
        best_exec = None
        best_code = samples[0]

        for code in samples:
            exec_res = execute_code(
                code=code,
                test_cases=problem.test_cases,
                starter_code=problem.starter_code,
                problem_prompt=problem.prompt,
                test_code=problem.test,
                entry_point=problem.entry_point,
            )
            total_exec_time += exec_res.execution_time
            if exec_res.passed:
                samples_passed += 1
                if best_exec is None or not best_exec.passed:
                    best_exec = exec_res
                    best_code = code
            elif best_exec is None:
                best_exec = exec_res
                best_code = code

        assert best_exec is not None
        return BenchmarkResult(
            problem_id=problem.id,
            problem_title=problem.title,
            difficulty=problem.difficulty,
            model=model_label,
            passed=samples_passed > 0,
            total_tests=best_exec.total_tests,
            passed_tests=best_exec.passed_tests,
            api_time=api_time,
            execution_time=total_exec_time,
            error=None if samples_passed > 0 else best_exec.error,
            error_type=None if samples_passed > 0 else best_exec.error_type,
            infra_error=False,
            stop_reason=meta.get("stop_reason"),
            generated_tokens=meta.get("generated_tokens"),
            num_samples=num_samples,
            samples_passed=samples_passed,
            question_id=problem.question_id,
            estimated_date=problem.estimated_date,
            generated_code=best_code if save_code else None,
        )

    except Exception as e:
        return BenchmarkResult(
            problem_id=problem.id,
            problem_title=problem.title,
            difficulty=problem.difficulty,
            model=model_label,
            passed=False,
            total_tests=len(problem.test_cases) or 1,
            passed_tests=0,
            api_time=0.0,
            execution_time=0.0,
            error=str(e)[:500],
            error_type="infra_error",
            infra_error=True,
            num_samples=num_samples,
            samples_passed=0,
            question_id=problem.question_id,
            estimated_date=problem.estimated_date,
        )


def _save_results(results: list[BenchmarkResult], path: Path, metadata: dict):
    """Save benchmark results and metadata to JSON."""
    payload = {
        **metadata,
        "total_results": len(results),
        "results": [asdict(r) for r in results],
    }
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
