#!/usr/bin/env python3
"""Prepare contamination-controlled, difficulty-stratified, AST/execution-verified SFT data."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import random
import re
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable, Optional


DEFAULT_TACO_DIFFICULTY_WEIGHTS = {
    "EASY": 0.20,
    "MEDIUM": 0.35,
    "MEDIUM_HARD": 0.30,
    "HARD": 0.15,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build clean, decontaminated, stratified SFT JSONL datasets."
    )
    parser.add_argument("--benchmark-ids", type=Path, required=True)
    parser.add_argument("--benchmark-problems", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--sources",
        nargs="+",
        choices=["taco_verified", "taco", "apps", "oss_instruct", "leetcode_pre2024", "kodcode"],
        default=["taco_verified", "oss_instruct"],
    )
    parser.add_argument(
        "--source-limits",
        nargs="*",
        default=[],
        metavar="SOURCE=COUNT",
        help="Optional per-source row caps, e.g. taco_verified=7000 oss_instruct=4000 leetcode_pre2024=4000.",
    )
    parser.add_argument(
        "--difficulty-weights",
        nargs="*",
        default=[],
        metavar="DIFF=WEIGHT",
        help="Optional algorithmic difficulty weights (default: EASY=0.20 MEDIUM=0.35 MEDIUM_HARD=0.30 HARD=0.15).",
    )
    parser.add_argument(
        "--max-solutions-per-problem",
        type=int,
        default=1,
        help="Keep up to N distinct verified solutions per algorithmic problem (default: 1).",
    )
    parser.add_argument(
        "--min-oss-code-chars",
        type=int,
        default=160,
        help="Minimum Python code length for OSS-Instruct rows to bias toward substantive tasks.",
    )
    parser.add_argument(
        "--verify-execution",
        action="store_true",
        help="Execute candidate solutions against embedded stdin/stdout test cases (up to 4 tests).",
    )
    parser.add_argument(
        "--exec-timeout",
        type=float,
        default=3.0,
        help="Per-test timeout in seconds when --verify-execution is enabled.",
    )
    parser.add_argument(
        "--skip-gfg",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Skip GeeksforGeeks rows in raw TACO whose tests mismatch stdin programs (default: True).",
    )
    parser.add_argument(
        "--protect-bigcodebench-hard",
        action="store_true",
        help="Exclude examples matching BigCodeBench-Hard (148 tasks).",
    )
    parser.add_argument(
        "--protect-bigcodebench-full",
        action="store_true",
        help="Exclude examples matching full BigCodeBench (1,140 tasks).",
    )
    parser.add_argument(
        "--protect-leetcode-test",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Exclude official newfacade/LeetCodeDataset test split (Aug 2024 - Mar 2025, 228 tasks).",
    )
    parser.add_argument(
        "--protect-leetcode-dev",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Exclude LeetCodeDataset train problems dated >= 2024-01-01 (dev split).",
    )
    parser.add_argument(
        "--allow-taco-leetcode",
        action="store_true",
        help="Allow LeetCode-origin rows inside TACO/APPS (default: False).",
    )
    parser.add_argument("--validation-size", type=int, default=500)
    parser.add_argument("--max-examples", type=int, default=None)
    parser.add_argument("--similarity-threshold", type=float, default=0.45)
    parser.add_argument("--containment-threshold", type=float, default=0.50)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def normalize_text(value: str) -> str:
    value = value.lower()
    value = re.sub(r"https?://\S+", " ", value)
    value = re.sub(r"[^a-z0-9]+", " ", value)
    return " ".join(value.split())


def slugify(value: str) -> str:
    return normalize_text(value).replace(" ", "-")


def shingles(value: str, size: int = 5) -> set[tuple[str, ...]]:
    tokens = normalize_text(value).split()
    if len(tokens) < size:
        return {tuple(tokens)} if tokens else set()
    return {tuple(tokens[i : i + size]) for i in range(len(tokens) - size + 1)}


def jaccard(left: set, right: set) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def containment(left: set, right: set) -> float:
    """Overlap divided by the smaller shingle set; catches subset/reframed duplicates."""
    if not left or not right:
        return 0.0
    return len(left & right) / min(len(left), len(right))


def parse_jsonish(value, fallback):
    if isinstance(value, type(fallback)):
        return value
    if not value:
        return fallback
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
            return parsed if isinstance(parsed, type(fallback)) else fallback
        except (TypeError, json.JSONDecodeError, ValueError):
            return fallback
    return fallback


def candidate_solutions(value) -> list[str]:
    """
    Safely unwrap solutions from either a list of strings OR a JSON-encoded list string.

    Fixes the P0 defect where raw TACO/APPS `solutions` JSON strings were previously
    returned verbatim as training targets.
    """
    if value is None:
        return []
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return []
        parsed = None
        if stripped.startswith("["):
            try:
                parsed = json.loads(stripped)
            except (TypeError, ValueError):
                parsed = None
        items = parsed if isinstance(parsed, list) else [stripped]
    elif isinstance(value, (list, tuple)):
        items = list(value)
    else:
        return []

    results: list[str] = []
    seen: set[str] = set()
    for item in items:
        if isinstance(item, str):
            s = item.strip()
            if len(s) >= 20 and s not in seen:
                seen.add(s)
                results.append(s)
    return results


def extract_fenced_python(text: str) -> str:
    """Extract Python code if wrapped in markdown fences; otherwise return text as-is."""
    if not text:
        return ""
    blocks = [
        m.strip()
        for m in re.findall(r"```(?:python|py)?\s*\n?(.*?)```", text, re.DOTALL | re.IGNORECASE)
        if m.strip()
    ]
    if blocks:
        return max(blocks, key=len)
    return text.strip()


def normalize_and_validate_python(raw_code: str) -> Optional[str]:
    """
    Clean markdown fences, convert tabs to 4 spaces with AST-equivalence check,
    verify valid Python 3 syntax, and reject bare JSON/constant literals.
    """
    code = extract_fenced_python(raw_code).strip()
    if len(code) < 20:
        return None

    try:
        orig_tree = ast.parse(code)
    except SyntaxError:
        return None

    # Reject trivial/corrupt targets such as a serialized JSON list or bare string literal.
    if not orig_tree.body:
        return None
    if len(orig_tree.body) == 1 and isinstance(orig_tree.body[0], ast.Expr):
        expr_val = orig_tree.body[0].value
        if isinstance(expr_val, (ast.List, ast.Dict, ast.Tuple, ast.Constant)):
            return None

    # Convert tabs to 4 spaces and confirm AST equivalence.
    if "\t" in code:
        detabbed = code.replace("\t", "    ")
        try:
            detabbed_tree = ast.parse(detabbed)
        except SyntaxError:
            return None
        if ast.dump(orig_tree) != ast.dump(detabbed_tree):
            return None
        code = detabbed

    return code


def normalize_difficulty(raw: str, source: str) -> str:
    """Normalize difficulty labels across TACO, APPS, LeetCode, and general sources."""
    val = str(raw or "").strip().upper().replace(" ", "_").replace("-", "_")
    if source in ("oss_instruct", "kodcode"):
        return "GENERAL"
    mapping = {
        "INTRODUCTORY": "EASY",
        "EASY": "EASY",
        "INTERVIEW": "MEDIUM",
        "MEDIUM": "MEDIUM",
        "MEDIUM_HARD": "MEDIUM_HARD",
        "COMPETITION": "HARD",
        "HARD": "HARD",
        "VERY_HARD": "HARD",
    }
    return mapping.get(val, "UNKNOWN")


def verify_stdin_solution(code: str, io_data: dict, max_tests: int = 4, timeout: float = 3.0) -> bool:
    """Optionally verify a stdin/stdout Python solution against embedded TACO/APPS tests."""
    inputs = io_data.get("inputs") or []
    outputs = io_data.get("outputs") or []
    if not inputs or not outputs or io_data.get("fn_name"):
        return True  # Cannot stdin-verify without stdin/stdout pairs.

    pairs = list(zip(inputs, outputs))[:max_tests]
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
            f.write(code)
            temp_path = f.name

        for inp, expected in pairs:
            inp_str = inp if isinstance(inp, str) else "\n".join(map(str, inp))
            exp_str = expected if isinstance(expected, str) else "\n".join(map(str, expected))
            res = subprocess.run(
                [sys.executable, temp_path],
                input=inp_str,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            if res.returncode != 0:
                return False
            actual_lines = [line.strip() for line in res.stdout.strip().splitlines()]
            expected_lines = [line.strip() for line in exp_str.strip().splitlines()]
            if actual_lines != expected_lines:
                return False
        return True
    except Exception:
        return False
    finally:
        if temp_path:
            Path(temp_path).unlink(missing_ok=True)


def build_interface_prompt(
    question: str,
    source: str,
    starter: str = "",
    fn_name: str = "",
) -> str:
    """Build an explicit interface prompt consistent across all sources and evaluation."""
    if starter:
        return (
            "Complete the starter code in Python. Keep all class names, method names, "
            "and parameter names unchanged. Output only one ```python code block with "
            "the complete solution and no explanation.\n\n"
            f"Problem:\n{question}\n\n"
            f"Starter code:\n```python\n{starter}\n```"
        )
    if fn_name:
        return (
            f"Write the Python function `{fn_name}` to solve this problem. "
            "Output only one ```python code block with the complete solution and no explanation.\n\n"
            f"Problem:\n{question}"
        )
    if source in ("taco_verified", "taco", "apps"):
        return (
            "Solve this programming problem in Python. Read from standard input and "
            "write to standard output. Output only one ```python code block with "
            "the complete solution and no explanation.\n\n"
            f"Problem:\n{question}"
        )
    # Practical general Python tasks (OSS-Instruct, KodCode)
    return (
        f"{question}\n\n"
        "Output only one ```python code block with the complete Python solution and no explanation."
    )


def format_examples_for_row(
    row: dict,
    max_solutions: int = 1,
    min_oss_code_chars: int = 160,
    verify_execution: bool = False,
    exec_timeout: float = 3.0,
) -> list[dict]:
    """Convert one raw dataset row into 0..max_solutions clean, validated chat examples."""
    source = str(row.get("_dataset_source") or "unknown")
    question = str(
        row.get("question")
        or row.get("problem_description")
        or row.get("instruction")
        or row.get("problem")
        or row.get("query")
        or ""
    ).strip()

    if not question:
        return []

    raw_solutions = candidate_solutions(
        row.get("solutions")
        or row.get("solution_code")
        or row.get("completion")
        or row.get("response")
        or row.get("solution")
        or row.get("answer")
    )
    if not raw_solutions:
        return []

    starter = str(row.get("starter_code") or "").strip()
    io_data = parse_jsonish(row.get("input_output"), {})
    fn_name = str(io_data.get("fn_name") or "").strip() if isinstance(io_data, dict) else ""

    valid_codes: list[str] = []
    seen_code_hashes: set[str] = set()
    for raw_sol in raw_solutions:
        code = normalize_and_validate_python(raw_sol)
        if not code:
            continue
        if source == "oss_instruct" and len(code) < min_oss_code_chars:
            continue
        code_hash = hashlib.sha256(code.encode()).hexdigest()
        if code_hash in seen_code_hashes:
            continue
        if verify_execution and source in ("taco", "apps", "taco_verified") and isinstance(io_data, dict):
            if not verify_stdin_solution(code, io_data, timeout=exec_timeout):
                continue
        seen_code_hashes.add(code_hash)
        valid_codes.append(code)
        if len(valid_codes) >= max_solutions:
            break

    if not valid_codes:
        return []

    user_prompt = build_interface_prompt(question, source=source, starter=starter, fn_name=fn_name)
    difficulty = normalize_difficulty(str(row.get("difficulty") or ""), source=source)
    interface = "starter_code" if starter else ("function" if fn_name else ("stdin_stdout" if source in ("taco_verified", "taco", "apps") else "general"))

    examples = []
    for code in valid_codes:
        assistant_content = f"```python\n{code}\n```"
        examples.append({
            "messages": [
                {"role": "user", "content": user_prompt},
                {"role": "assistant", "content": assistant_content},
            ],
            "question": question,
            "solution": code,
            "difficulty": difficulty,
            "interface": interface,
            "source": source,
            "origin_platform": str(row.get("source") or ""),
            "url": str(row.get("url") or ""),
        })
    return examples


def load_benchmark(
    benchmark_ids_path: Path,
    problems_path: Path | None,
    protect_bigcodebench_hard: bool,
    protect_bigcodebench_full: bool = False,
    protect_leetcode_test: bool = True,
    protect_leetcode_dev: bool = True,
) -> tuple[set[str], list[set], dict[str, int]]:
    """
    Load all protected benchmark problem IDs and token shingles.
    Fails closed if expected protected benchmark counts are not met.
    """
    from datasets import load_dataset

    expected_qg = json.loads(benchmark_ids_path.read_text())
    benchmark_ids = {slugify(item) for item in expected_qg}

    if problems_path and problems_path.exists():
        raw_train = json.loads(problems_path.read_text())
    else:
        raw_train = list(load_dataset("newfacade/LeetCodeDataset", split="train"))

    benchmark_shingles: list[set] = []
    protected_counts = {
        "question_gauntlet": 0,
        "leetcode_dev_2024": 0,
        "leetcode_test": 0,
        "bigcodebench_hard": 0,
        "bigcodebench_full": 0,
    }

    for problem in raw_train:
        task_id = slugify(str(problem.get("task_id", problem.get("question_id", ""))))
        statement = str(problem.get("problem_description") or "")
        est_date = str(problem.get("estimated_date") or "")

        is_qg = task_id in benchmark_ids
        is_dev = protect_leetcode_dev and est_date >= "2024-01-01"
        if not (is_qg or is_dev):
            continue

        if task_id:
            benchmark_ids.add(task_id)
        if statement:
            benchmark_ids.add(slugify(statement[:200]))
            benchmark_shingles.append(shingles(statement))
        if is_qg:
            protected_counts["question_gauntlet"] += 1
        elif is_dev:
            protected_counts["leetcode_dev_2024"] += 1

    if protected_counts["question_gauntlet"] != len(expected_qg):
        raise RuntimeError(
            f"Contamination guard failed: expected {len(expected_qg)} Question Gauntlet tasks, "
            f"loaded {protected_counts['question_gauntlet']}."
        )

    if protect_leetcode_test:
        raw_test = load_dataset("newfacade/LeetCodeDataset", split="test")
        for problem in raw_test:
            task_id = slugify(str(problem.get("task_id", problem.get("question_id", ""))))
            statement = str(problem.get("problem_description") or "")
            if task_id:
                benchmark_ids.add(task_id)
            if statement:
                benchmark_ids.add(slugify(statement[:200]))
                benchmark_shingles.append(shingles(statement))
                protected_counts["leetcode_test"] += 1
        if protected_counts["leetcode_test"] < 200:
            raise RuntimeError(
                f"Contamination guard failed: expected >= 200 LeetCodeDataset test tasks, "
                f"loaded {protected_counts['leetcode_test']}."
            )

    if protect_bigcodebench_hard:
        bcb_hard = load_dataset("bigcode/bigcodebench-hard", split="v0.1.4")
        for problem in bcb_hard:
            task_id = str(problem.get("task_id") or problem.get("_id") or "")
            statement = str(
                problem.get("instruct_prompt")
                or problem.get("complete_prompt")
                or problem.get("question")
                or ""
            )
            if task_id:
                benchmark_ids.add(slugify(task_id))
            if statement:
                benchmark_ids.add(slugify(statement[:200]))
                benchmark_shingles.append(shingles(statement))
                protected_counts["bigcodebench_hard"] += 1
        if protected_counts["bigcodebench_hard"] != 148:
            raise RuntimeError(
                f"Contamination guard failed: expected 148 BigCodeBench-Hard tasks, "
                f"loaded {protected_counts['bigcodebench_hard']}."
            )

    if protect_bigcodebench_full:
        bcb_full = load_dataset("bigcode/bigcodebench", split="v0.1.4")
        for problem in bcb_full:
            task_id = str(problem.get("task_id") or problem.get("_id") or "")
            statement = str(
                problem.get("instruct_prompt")
                or problem.get("complete_prompt")
                or ""
            )
            if task_id:
                benchmark_ids.add(slugify(task_id))
            if statement:
                benchmark_ids.add(slugify(statement[:200]))
                benchmark_shingles.append(shingles(statement))
                protected_counts["bigcodebench_full"] += 1
        if protected_counts["bigcodebench_full"] < 1000:
            raise RuntimeError(
                f"Contamination guard failed: expected >= 1000 BigCodeBench full tasks, "
                f"loaded {protected_counts['bigcodebench_full']}."
            )

    return benchmark_ids, benchmark_shingles, protected_counts


def load_sources(names: Iterable[str]) -> Iterable[dict]:
    from datasets import load_dataset

    hf_specs = {
        "taco_verified": ("likaixin/TACO-verified", "train", False),
        "taco": ("BAAI/TACO", "train", True),
        "apps": ("codeparrot/apps", "train", True),
        "oss_instruct": ("bigcode/self-oss-instruct-sc2-exec-filter-50k", "train", False),
        "leetcode_pre2024": ("newfacade/LeetCodeDataset", "train", False),
        "kodcode": ("KodCode/KodCode-V1", "train", False),
    }
    for name in names:
        repo_id, split, trust_rc = hf_specs[name]
        kwargs = {"split": split}
        if trust_rc:
            kwargs["trust_remote_code"] = True
        dataset = load_dataset(repo_id, **kwargs)
        for row in dataset:
            row_dict = dict(row)
            if name == "leetcode_pre2024":
                est_date = str(row_dict.get("estimated_date") or "")
                # Strictly exclude 2024+ problems to keep dev/test splits temporally clean.
                if not est_date or est_date >= "2024-01-01":
                    continue
            row_dict["_dataset_source"] = name
            yield row_dict


def sample_stratified_by_difficulty(
    rows: list[dict],
    limit: int,
    weights: dict[str, float],
    rng: random.Random,
) -> list[dict]:
    """
    Sample up to `limit` rows according to target difficulty proportions
    (e.g. 20% EASY, 35% MEDIUM, 30% MEDIUM_HARD, 15% HARD), filling shortfalls
    from remaining prioritized buckets (MEDIUM -> MEDIUM_HARD -> HARD -> EASY -> UNKNOWN).
    """
    if limit >= len(rows):
        out = list(rows)
        rng.shuffle(out)
        return out

    by_diff: dict[str, list[dict]] = defaultdict(list)
    for item in rows:
        by_diff[item["difficulty"]].append(item)
    for bucket in by_diff.values():
        rng.shuffle(bucket)

    total_w = sum(weights.values()) or 1.0
    selected: list[dict] = []
    used_counts: dict[str, int] = defaultdict(int)

    for diff, w in weights.items():
        quota = int(round(limit * (w / total_w)))
        avail = by_diff.get(diff, [])
        take = min(quota, len(avail))
        selected.extend(avail[:take])
        used_counts[diff] = take

    # Backfill any shortfall prioritizing Medium & Medium-Hard first.
    backfill_order = ["MEDIUM", "MEDIUM_HARD", "HARD", "EASY", "UNKNOWN", "GENERAL"]
    for diff in backfill_order:
        if len(selected) >= limit:
            break
        avail = by_diff.get(diff, [])
        start = used_counts[diff]
        need = limit - len(selected)
        if start < len(avail):
            take = min(need, len(avail) - start)
            selected.extend(avail[start : start + take])
            used_counts[diff] += take

    rng.shuffle(selected)
    return selected[:limit]


def stratified_train_val_split(
    rows: list[dict],
    validation_size: int,
    rng: random.Random,
) -> tuple[list[dict], list[dict]]:
    """Split rows into train and validation stratified by (source, difficulty)."""
    if not rows:
        return [], []
    val_target = min(validation_size, max(1, len(rows) // 10))
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for item in rows:
        groups[(item["source"], item["difficulty"])].append(item)

    val: list[dict] = []
    train: list[dict] = []
    total = len(rows)
    for key, items in sorted(groups.items()):
        rng.shuffle(items)
        g_val = max(1, round(val_target * len(items) / total)) if len(items) >= 4 else 0
        val.extend(items[:g_val])
        train.extend(items[g_val:])

    # Adjust exact validation size if rounding slightly overshot or undershot.
    rng.shuffle(val)
    rng.shuffle(train)
    if len(val) > val_target:
        overflow = val[val_target:]
        val = val[:val_target]
        train.extend(overflow)
    elif len(val) < val_target and len(train) > 1:
        need = min(val_target - len(val), len(train) - 1)
        val.extend(train[:need])
        train = train[need:]

    rng.shuffle(train)
    rng.shuffle(val)
    return train, val


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)

    source_limits: dict[str, int] = {}
    for item in args.source_limits:
        source, sep, count = item.partition("=")
        if not sep or source not in args.sources:
            raise ValueError(f"Invalid --source-limits value: {item}")
        source_limits[source] = int(count)

    diff_weights = dict(DEFAULT_TACO_DIFFICULTY_WEIGHTS)
    if args.difficulty_weights:
        diff_weights = {}
        for item in args.difficulty_weights:
            diff, sep, weight = item.partition("=")
            if not sep:
                raise ValueError(f"Invalid --difficulty-weights value: {item}")
            diff_weights[diff.upper()] = float(weight)

    benchmark_ids, benchmark_shingles, protected_counts = load_benchmark(
        args.benchmark_ids,
        args.benchmark_problems,
        protect_bigcodebench_hard=args.protect_bigcodebench_hard,
        protect_bigcodebench_full=args.protect_bigcodebench_full,
        protect_leetcode_test=args.protect_leetcode_test,
        protect_leetcode_dev=args.protect_leetcode_dev,
    )

    accepted: list[dict] = []
    seen_hashes: set[str] = set()
    rejection_counts: dict[str, int] = {}

    def reject(reason: str) -> None:
        rejection_counts[reason] = rejection_counts.get(reason, 0) + 1

    for row in load_sources(args.sources):
        src_name = str(row.get("_dataset_source") or "unknown")
        origin = str(row.get("source") or "").lower()
        url = str(row.get("url") or "").lower()

        if src_name in ("taco", "taco_verified", "apps"):
            if not args.allow_taco_leetcode and ("leetcode" in url or "leetcode" in origin):
                reject("leetcode_source")
                continue
            if args.skip_gfg and src_name == "taco" and ("geeksforgeeks" in origin or "geeksforgeeks" in url):
                reject("geeksforgeeks_stdin_mismatch")
                continue

        examples = format_examples_for_row(
            row,
            max_solutions=args.max_solutions_per_problem,
            min_oss_code_chars=args.min_oss_code_chars,
            verify_execution=args.verify_execution,
            exec_timeout=args.exec_timeout,
        )
        if not examples:
            reject("invalid_or_missing_code")
            continue

        question = examples[0]["question"]
        normalized = normalize_text(question)
        digest = hashlib.sha256(normalized.encode()).hexdigest()
        if digest in seen_hashes:
            reject("duplicate")
            continue

        candidate_ids = {
            slugify(str(row.get("name") or "")),
            slugify(str(row.get("task_id") or row.get("problem_id") or "")),
            slugify(url.rsplit("/", 1)[-1]),
            slugify(question[:200]),
        }
        if any(item and item in benchmark_ids for item in candidate_ids):
            reject("benchmark_id_match")
            continue

        cand_shingles = shingles(question)
        if any(
            jaccard(cand_shingles, bench) >= args.similarity_threshold
            or containment(cand_shingles, bench) >= args.containment_threshold
            for bench in benchmark_shingles
        ):
            reject("benchmark_similarity")
            continue

        seen_hashes.add(digest)
        for ex in examples:
            ex["statement_sha256"] = digest
            accepted.append(ex)

    # Apply per-source limits with difficulty stratification on algorithmic sources.
    by_source: dict[str, list[dict]] = defaultdict(list)
    for item in accepted:
        by_source[item["source"]].append(item)

    sampled: list[dict] = []
    for source in args.sources:
        rows = by_source.get(source, [])
        limit = source_limits.get(source, len(rows))
        if source in ("taco_verified", "taco", "apps"):
            chosen = sample_stratified_by_difficulty(rows, limit=limit, weights=diff_weights, rng=rng)
        else:
            rng.shuffle(rows)
            chosen = rows[:limit]
        sampled.extend(chosen)

    rng.shuffle(sampled)
    if args.max_examples:
        sampled = sampled[: args.max_examples]

    if not sampled:
        raise RuntimeError("No training examples survived filtering. Check source names and filters.")

    train, validation = stratified_train_val_split(sampled, args.validation_size, rng=rng)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in [("train", train), ("validation", validation)]:
        path = args.output_dir / f"{name}.jsonl"
        with path.open("w") as handle:
            for row in rows:
                handle.write(json.dumps(row) + "\n")

    source_counts = Counter(item["source"] for item in sampled)
    diff_counts = Counter(item["difficulty"] for item in sampled)
    iface_counts = Counter(item["interface"] for item in sampled)
    sol_chars_by_source: dict[str, int] = defaultdict(int)
    for item in sampled:
        sol_chars_by_source[item["source"]] += len(item["solution"])
    total_sol_chars = sum(sol_chars_by_source.values()) or 1

    manifest = {
        "seed": args.seed,
        "sources": args.sources,
        "source_limits": source_limits,
        "difficulty_weights": diff_weights,
        "accepted_by_source": {s: source_counts.get(s, 0) for s in args.sources},
        "accepted_by_difficulty": dict(diff_counts),
        "accepted_by_interface": dict(iface_counts),
        "solution_char_share_by_source": {
            s: round(sol_chars_by_source.get(s, 0) / total_sol_chars, 4)
            for s in args.sources
        },
        "license_notes": (
            ["KodCode-V1 is licensed CC BY-NC 4.0 (non-commercial research only)."]
            if "kodcode" in args.sources
            else []
        ),
        "similarity_threshold": args.similarity_threshold,
        "containment_threshold": args.containment_threshold,
        "benchmark_shingle_count": len(benchmark_shingles),
        "protected_benchmarks": protected_counts,
        "train_count": len(train),
        "validation_count": len(validation),
        "rejections": rejection_counts,
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
