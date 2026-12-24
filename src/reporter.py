"""Generate reports from benchmark results with error taxonomy and pass@k."""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

try:
    from tabulate import tabulate
except ImportError:
    def tabulate(rows, headers=(), tablefmt="github"):
        lines = []
        if headers:
            lines.append("| " + " | ".join(str(h) for h in headers) + " |")
            lines.append("| " + " | ".join("---" for _ in headers) + " |")
        for row in rows:
            lines.append("| " + " | ".join(str(c) for c in row) + " |")
        return "\n".join(lines)


@dataclass
class ModelStats:
    """Statistics for a single model."""

    model: str
    total_problems: int
    passed: int
    failed: int
    infra_errors: int
    pass_rate: float
    pass_at_k: dict[int, float]
    avg_api_time: float
    avg_exec_time: float
    median_tokens: float
    by_difficulty: dict
    error_counts: dict[str, int]


def _unbiased_pass_at_k(n: int, c: int, k: int) -> float:
    if n < k or k <= 0:
        return 1.0 if c > 0 else 0.0
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def load_results(path: Path) -> list[dict]:
    """Load results from JSON file."""
    with open(path, "r") as f:
        data = json.load(f)
    return data.get("results", [])


def compute_stats(results: list[dict]) -> dict[str, ModelStats]:
    """Compute statistics for each model."""
    by_model = defaultdict(list)
    for r in results:
        by_model[r["model"]].append(r)

    stats = {}
    for model, model_results in by_model.items():
        passed = sum(1 for r in model_results if r["passed"])
        infra_errors = sum(1 for r in model_results if r.get("infra_error"))
        failed = len(model_results) - passed

        by_diff = defaultdict(lambda: {"passed": 0, "total": 0})
        error_counts: Counter = Counter()

        for r in model_results:
            diff = r.get("difficulty", "Unknown")
            by_diff[diff]["total"] += 1
            if r["passed"]:
                by_diff[diff]["passed"] += 1
            else:
                etype = r.get("error_type") or ("infra_error" if r.get("infra_error") else "unknown")
                error_counts[etype] += 1

        max_n = max((int(r.get("num_samples", 1)) for r in model_results), default=1)
        pass_at_k = {}
        for k in [1, 5, 10]:
            if k <= max_n:
                vals = [
                    _unbiased_pass_at_k(
                        int(r.get("num_samples", 1)),
                        int(r.get("samples_passed", int(r["passed"]))),
                        k,
                    )
                    for r in model_results
                ]
                pass_at_k[k] = (sum(vals) / len(vals) * 100.0) if vals else 0.0

        api_times = [r["api_time"] for r in model_results if r.get("api_time", 0) > 0]
        exec_times = [r["execution_time"] for r in model_results if r.get("execution_time", 0) > 0]
        tokens = sorted(r["generated_tokens"] for r in model_results if r.get("generated_tokens") is not None)
        median_toks = float(tokens[len(tokens) // 2]) if tokens else 0.0

        stats[model] = ModelStats(
            model=model,
            total_problems=len(model_results),
            passed=passed,
            failed=failed,
            infra_errors=infra_errors,
            pass_rate=(passed / len(model_results) * 100.0) if model_results else 0.0,
            pass_at_k=pass_at_k,
            avg_api_time=sum(api_times) / len(api_times) if api_times else 0.0,
            avg_exec_time=sum(exec_times) / len(exec_times) if exec_times else 0.0,
            median_tokens=median_toks,
            by_difficulty=dict(by_diff),
            error_counts=dict(error_counts),
        )
    return stats


def generate_report(
    results_path: Path,
    output_path: Optional[Path] = None,
) -> str:
    """Generate a markdown report and companion summary JSON from benchmark results."""
    results = load_results(results_path)
    stats = compute_stats(results)

    report_lines = [
        "# Question Gauntlet Benchmark Results\n",
        f"*Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | Source: `{results_path.name}`*\n",
        "## Summary\n",
    ]

    summary_table = []
    for model, s in stats.items():
        p1 = s.pass_at_k.get(1, s.pass_rate)
        p5 = f"{s.pass_at_k[5]:.1f}%" if 5 in s.pass_at_k else "-"
        summary_table.append([
            model,
            s.total_problems,
            s.passed,
            s.failed,
            s.infra_errors,
            f"{p1:.1f}%",
            p5,
            f"{s.median_tokens:.0f}" if s.median_tokens else "-",
            f"{s.avg_api_time:.2f}s",
        ])

    headers = [
        "Model", "Problems", "Passed", "Failed", "Infra Err",
        "pass@1", "pass@5", "Med Toks", "Avg Gen Time",
    ]
    report_lines.append(tabulate(summary_table, headers=headers, tablefmt="github"))
    report_lines.append("\n## Results by Difficulty\n")

    for model, s in stats.items():
        report_lines.append(f"### {model}\n")
        diff_table = []
        for diff in ["Easy", "Medium", "Hard"]:
            if diff in s.by_difficulty:
                d = s.by_difficulty[diff]
                rate = d["passed"] / d["total"] * 100.0 if d["total"] > 0 else 0.0
                diff_table.append([diff, d["total"], d["passed"], f"{rate:.1f}%"])
        if diff_table:
            report_lines.append(
                tabulate(diff_table, headers=["Difficulty", "Total", "Passed", "Rate"], tablefmt="github")
            )
            report_lines.append("")

        if s.error_counts:
            err_rows = [[k, v] for k, v in sorted(s.error_counts.items(), key=lambda x: -x[1])]
            report_lines.append("**Failure Taxonomy:**\n")
            report_lines.append(tabulate(err_rows, headers=["Error Type", "Count"], tablefmt="github"))
            report_lines.append("")

    if len(stats) >= 2:
        report_lines.append("## Paired Model Comparison\n")
        models = list(stats.keys())
        m1, m2 = models[0], models[1]
        by_problem = defaultdict(dict)
        for r in results:
            by_problem[r["problem_id"]][r["model"]] = r["passed"]

        both_pass = both_fail = m1_only = m2_only = 0
        for model_results in by_problem.values():
            p1 = model_results.get(m1, False)
            p2 = model_results.get(m2, False)
            if p1 and p2:
                both_pass += 1
            elif not p1 and not p2:
                both_fail += 1
            elif p1:
                m1_only += 1
            else:
                m2_only += 1

        report_lines.append(
            tabulate(
                [
                    ["Both pass", both_pass],
                    ["Both fail", both_fail],
                    [f"Only {m1} passes (regressions)", m1_only],
                    [f"Only {m2} passes (gains)", m2_only],
                    ["Net gain", m2_only - m1_only],
                ],
                headers=["Outcome", "Count"],
                tablefmt="github",
            )
        )
        report_lines.append("")

    report_lines.append("## Sample Failures\n")
    for model in stats:
        failed = [r for r in results if r["model"] == model and not r["passed"]]
        if failed:
            report_lines.append(f"### {model} ({len(failed)} failures)\n")
            for r in failed[:15]:
                etype = r.get("error_type") or "unknown"
                error = (r.get("error") or "Wrong answer")[:100]
                report_lines.append(f"- **{r['problem_title']}** [{r['difficulty']}] (`{etype}`): {error}")
            if len(failed) > 15:
                report_lines.append(f"- ... and {len(failed) - 15} more")
            report_lines.append("")

    report = "\n".join(report_lines)

    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(report)
        print(f"Report saved to {output_path}")
        summary_path = output_path.with_suffix(".summary.json")
        generate_summary_json(results, stats, summary_path)

    return report


def generate_summary_json(results: list[dict], stats: dict, output_path: Path):
    """Generate a structured summary JSON."""
    summary = {"timestamp": datetime.now().isoformat(), "models": {}}
    for model, s in stats.items():
        diff_stats = {}
        for diff in ["Easy", "Medium", "Hard"]:
            if diff in s.by_difficulty:
                d = s.by_difficulty[diff]
                diff_stats[diff.lower()] = {
                    "total": d["total"],
                    "passed": d["passed"],
                    "pass_rate": round(d["passed"] / d["total"] * 100.0, 1) if d["total"] else 0.0,
                }
        summary["models"][model] = {
            "overall": {
                "total": s.total_problems,
                "passed": s.passed,
                "failed": s.failed,
                "infra_errors": s.infra_errors,
                "pass_rate": round(s.pass_rate, 1),
                "pass_at_k": {f"pass@{k}": round(v, 1) for k, v in s.pass_at_k.items()},
            },
            "by_difficulty": diff_stats,
            "error_counts": s.error_counts,
            "timing": {
                "avg_generation_time": round(s.avg_api_time, 2),
                "avg_execution_time": round(s.avg_exec_time, 3),
                "median_tokens": s.median_tokens,
            },
        }
    output_path.write_text(json.dumps(summary, indent=2))
    print(f"Summary saved to {output_path}")
