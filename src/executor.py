"""Sandboxed code executor for running generated solutions."""

from __future__ import annotations

import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from functools import lru_cache

import config
from src.generation import python_blocks

SPECIAL_TOKENS = (
    "<|im_end|>",
    "<|im_start|>",
    "<|endoftext|>",
    "<｜begin▁of▁sentence｜>",
    "<｜end▁of▁sentence｜>",
    "<|eot_id|>",
    "<|EOT|>",
)


@dataclass
class ExecutionResult:
    """Result of executing code against test cases."""

    passed: bool
    total_tests: int
    passed_tests: int
    execution_time: float
    error: str | None = None
    error_type: str | None = None
    details: list | None = None


def strip_special_tokens(text: str) -> str:
    """Remove leaked model special tokens from generated output."""
    if not text:
        return ""
    cleaned = text
    for tok in SPECIAL_TOKENS:
        cleaned = cleaned.replace(tok, "")
    return cleaned


def _extract_method_name(entry_point: str = "", starter_code: str = "") -> str:
    """Infer expected entry-point method/function name."""
    if entry_point:
        cleaned = entry_point.strip()
        if "." in cleaned:
            return cleaned.rsplit(".", 1)[-1]
        return cleaned
    if starter_code:
        matches = re.findall(r"def\s+(\w+)\s*\(", starter_code)
        for name in matches:
            if not name.startswith("__"):
                return name
        if matches:
            return matches[0]
    return ""


def extract_code(
    response: str,
    entry_point: str = "",
    starter_code: str = "",
) -> str:
    """
    Extract Python code from a model response.

    Prefers fenced code blocks that define the expected entry point (or `class Solution`),
    instead of blindly picking the longest block.
    """
    cleaned = strip_special_tokens(response or "")
    if not cleaned.strip():
        return ""

    blocks = python_blocks(cleaned)

    # Also handle an unclosed trailing code fence (e.g. truncated generation).
    if not blocks:
        unclosed = re.search(r"```(?:python|py)?\s*\n(.*)", cleaned, re.DOTALL | re.IGNORECASE)
        if unclosed and unclosed.group(1).strip():
            blocks = [unclosed.group(1).strip()]

    if blocks:
        method_name = _extract_method_name(entry_point, starter_code)
        if method_name:
            method = re.compile(rf"\bdef\s+{re.escape(method_name)}\s*\(")
            for block in reversed(blocks):
                if method.search(block):
                    return block
        for block in reversed(blocks):
            if "class Solution" in block:
                return block
        return max(blocks, key=len)

    # Raw code without fences (common for base models or pre-opened ```python prompts).
    code = cleaned.strip()
    if code.endswith("```"):
        code = code[:-3].strip()
    return code


def normalize_code(code: str, starter_code: str = "") -> str:
    """
    Normalize generated code to match expected Solution class format.
    If code doesn't have 'class Solution' when starter_code requires it, wrap it.
    """
    if not code:
        return code

    code = strip_special_tokens(code).replace("\t", "    ")

    if "class Solution" in code or (starter_code and "class Solution" not in starter_code):
        return code

    if not _extract_method_name(starter_code=starter_code):
        return code

    if "def " in code:
        gen_func_match = re.search(r"def\s+\w+\s*\([^)]*\).*?:", code, re.DOTALL)
        if gen_func_match:
            func_code = code[gen_func_match.start():]
            indented = "\n".join(
                ("    " + line if line.strip() else "") for line in func_code.splitlines()
            )
            return f"class Solution:\n{indented}"

    wrapped = starter_code.rstrip()
    if wrapped.endswith(":"):
        indented = "\n".join("        " + line for line in code.strip().splitlines())
        return f"{wrapped}\n{indented}"

    return code


def classify_error(error_text: str | None) -> str | None:
    """Classify an execution error string into a standard failure taxonomy."""
    if not error_text:
        return None
    lower = error_text.lower()
    if "timeout" in lower:
        return "timeout"
    if "syntaxerror" in lower or "indentationerror" in lower or "taberror" in lower:
        return "syntax_error"
    if "assertionerror" in lower:
        return "assertion_error"
    if "modulenotfounderror" in lower or "importerror" in lower:
        return "import_error"
    if "memoryerror" in lower or "killed" in lower:
        return "memory_error"
    if "no code" in lower:
        return "no_code"
    return "runtime_error"


@lru_cache(maxsize=8)
def _sandbox_preamble(memory_limit_mb: int = 1024, block_network: bool = True) -> str:
    """Generate lightweight subprocess isolation code (memory caps + network block)."""
    lines = ["import sys"]
    if memory_limit_mb and memory_limit_mb > 0:
        limit_bytes = int(memory_limit_mb) * 1024 * 1024
        lines.extend([
            "try:",
            "    import resource",
            "    if sys.platform.startswith('linux'):",
            f"        resource.setrlimit(resource.RLIMIT_AS, ({limit_bytes}, {limit_bytes}))",
            "except Exception:",
            "    pass",
        ])
    if block_network:
        lines.extend([
            "try:",
            "    import socket",
            "    def _blocked_network(*args, **kwargs):",
            "        raise RuntimeError('Network access is disabled during evaluation')",
            "    socket.socket = _blocked_network",
            "    socket.create_connection = _blocked_network",
            "except Exception:",
            "    pass",
        ])
    return "\n".join(lines)


@lru_cache(maxsize=1)
def _count_assertions(test_code: str) -> int:
    """Reuse the assertion count across samples of the same problem."""
    count = sum(1 for line in test_code.splitlines() if line.lstrip().startswith("assert "))
    return max(count, 1)


def execute_official_test(
    code: str,
    problem_prompt: str,
    test_code: str,
    entry_point: str,
    starter_code: str = "",
    timeout: int = config.EXECUTION_TIMEOUT,
    memory_limit_mb: int = 1024,
) -> ExecutionResult:
    """
    Execute generated code against official `newfacade/LeetCodeDataset` tests:
    `problem.prompt + normalized_code + problem.test + check(entry_point)`.
    """
    total_asserts = _count_assertions(test_code)
    if not code or not code.strip():
        return ExecutionResult(
            passed=False,
            total_tests=total_asserts,
            passed_tests=0,
            execution_time=0.0,
            error="No code provided",
            error_type="no_code",
        )

    normalized_code = normalize_code(code, starter_code)
    script = "\n\n".join([
        _sandbox_preamble(memory_limit_mb=memory_limit_mb, block_network=True),
        problem_prompt or "",
        normalized_code,
        test_code,
        "if __name__ == '__main__':",
        f"    check({entry_point})",
    ])

    return _run_script(script, total_asserts, timeout, official=True)


def _run_script(script: str, total: int, timeout: int, *, official: bool) -> ExecutionResult:
    # A fresh interpreter isolates each submission. Piping the harness avoids a file per sample.
    env = {
        "PATH": os.environ.get("PATH", ""),
        "PYTHONNOUSERSITE": "0",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONSAFEPATH": "1",
    } if official else None
    start = time.perf_counter()
    try:
        result = subprocess.run(
            [sys.executable, "-"],
            input=script,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
            check=False,
        )
    except subprocess.TimeoutExpired:
        error = f"Timeout after {timeout} seconds"
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        error = str(exc)[:500]
    else:
        elapsed = time.perf_counter() - start
        if not official:
            return _parse_results(result, total, elapsed)
        if result.returncode == 0:
            return ExecutionResult(True, total, total, elapsed)

        raw = (result.stderr or result.stdout or f"Process exited with code {result.returncode}").strip()
        lines = [line for line in raw.splitlines() if line.strip()]
        return ExecutionResult(
            False, total, 0, elapsed, (lines[-1] if lines else raw)[:500], classify_error(raw), lines[-5:]
        )

    return ExecutionResult(False, total, 0, time.perf_counter() - start, error, classify_error(error))


def execute_code(
    code: str,
    test_cases: list[dict],
    starter_code: str = "",
    timeout: int = config.EXECUTION_TIMEOUT,
    problem_prompt: str = "",
    test_code: str = "",
    entry_point: str = "",
    memory_limit_mb: int = 1024,
) -> ExecutionResult:
    """
    Execute generated code in a sandboxed subprocess.

    Uses the official `LeetCodeDataset` `check(entry_point)` harness whenever
    `test_code` and `entry_point` are provided; otherwise falls back to legacy
    `test_cases` execution.
    """
    if test_code and entry_point:
        return execute_official_test(
            code=code,
            problem_prompt=problem_prompt,
            test_code=test_code,
            entry_point=entry_point,
            starter_code=starter_code,
            timeout=timeout,
            memory_limit_mb=memory_limit_mb,
        )

    if not code or not test_cases:
        return ExecutionResult(
            passed=False,
            total_tests=len(test_cases),
            passed_tests=0,
            execution_time=0.0,
            error="No code or test cases provided",
            error_type="no_code",
        )

    normalized_code = normalize_code(code, starter_code)
    expected_method = _extract_method_name(entry_point=entry_point, starter_code=starter_code)
    test_script = _build_legacy_test_script(
        normalized_code,
        test_cases,
        expected_method=expected_method,
        memory_limit_mb=memory_limit_mb,
    )

    return _run_script(test_script, len(test_cases), timeout, official=False)


def verify_harness(problems: list, timeout: int = 15) -> tuple[int, list[tuple[str, str]]]:
    """Run official tests on all reference solutions to confirm harness integrity."""
    passed = 0
    failures: list[tuple[str, str]] = []
    for p in problems:
        res = execute_code(
            code=p.solution,
            test_cases=p.test_cases,
            starter_code=p.starter_code,
            timeout=timeout,
            problem_prompt=p.prompt,
            test_code=p.test,
            entry_point=p.entry_point,
        )
        if res.passed:
            passed += 1
        else:
            failures.append((p.id, res.error or "Unknown error"))
    return passed, failures


def _build_legacy_test_script(
    code: str,
    test_cases: list[dict],
    expected_method: str = "",
    memory_limit_mb: int = 1024,
) -> str:
    """Build a fallback Python script when official `test`/`entry_point` are absent."""
    preamble = _sandbox_preamble(memory_limit_mb=memory_limit_mb, block_network=True)
    imports = """
from typing import List, Optional, Dict, Set, Tuple, Any
from collections import defaultdict, Counter, deque, OrderedDict
from math import inf, ceil, floor, sqrt, gcd, log, log2, isqrt, comb, factorial
from functools import cache, lru_cache, reduce
from itertools import (
    accumulate, pairwise, permutations, combinations,
    product, count, groupby, chain, zip_longest
)
from bisect import bisect_left, bisect_right, insort_left, insort_right
from string import ascii_lowercase, ascii_uppercase, ascii_letters, digits
import heapq
from heapq import heappush, heappop, heapify, heappushpop, heapreplace
import bisect
import math
import itertools
import functools
import re
import string

class ListNode:
    def __init__(self, val=0, next=None):
        self.val = val
        self.next = next

class TreeNode:
    def __init__(self, val=0, left=None, right=None):
        self.val = val
        self.left = left
        self.right = right
"""

    test_runner = f"""
EXPECTED_METHOD = {expected_method!r}

def parse_input_string(inp_str):
    if not inp_str or not isinstance(inp_str, str):
        return {{}}
    args = {{}}
    parts = []
    current = ""
    depth = 0
    in_string = False
    string_char = None
    for char in inp_str:
        if char in '"\\'' and not in_string:
            in_string = True
            string_char = char
        elif char == string_char and in_string:
            in_string = False
        elif char in '([{{':
            depth += 1
        elif char in ')]}}':
            depth -= 1
        if char == ',' and depth == 0 and not in_string:
            parts.append(current.strip())
            current = ""
        else:
            current += char
    if current.strip():
        parts.append(current.strip())
    for part in parts:
        if '=' in part:
            name, value = part.split('=', 1)
            name, value = name.strip(), value.strip()
            try:
                args[name] = eval(value)
            except Exception:
                args[name] = value
    return args

def run_tests():
    passed = 0
    total = len(TEST_CASES)
    for i, test in enumerate(TEST_CASES):
        if run_single_test(test):
            passed += 1
            print(f"PASS: Test {{i+1}}")
        else:
            print(f"FAIL: Test {{i+1}}")
    print(f"RESULT: {{passed}}/{{total}}")
    return passed == total

def run_single_test(test):
    try:
        inp = test.get('input', '')
        expected = test.get('expected', '')
        sol = Solution()
        if EXPECTED_METHOD and hasattr(sol, EXPECTED_METHOD):
            method = getattr(sol, EXPECTED_METHOD)
        else:
            methods = [m for m in dir(sol) if not m.startswith('_') and callable(getattr(sol, m))]
            if not methods:
                print("No methods found in Solution", file=sys.stderr)
                return False
            method = getattr(sol, methods[0])
        if isinstance(inp, str) and '=' in inp:
            args_dict = parse_input_string(inp)
            import inspect
            try:
                sig = inspect.signature(method)
                param_names = sig.parameters
                args = [args_dict[p] for p in param_names if p in args_dict]
            except Exception:
                args = list(args_dict.values())
        elif isinstance(inp, str):
            try:
                args = [eval(inp)]
            except Exception:
                args = [inp]
        else:
            args = [inp] if not isinstance(inp, (list, tuple)) else list(inp)
        result = method(*args)
        if isinstance(expected, str):
            try:
                expected_val = eval(expected)
            except Exception:
                expected_val = expected
        else:
            expected_val = expected
        return result == expected_val
    except Exception as e:
        print(f"Test execution error: {{e}}", file=sys.stderr)
        return False

if __name__ == '__main__':
    sys.exit(0 if run_tests() else 1)
"""

    test_cases_str = f"TEST_CASES = {test_cases!r}"
    return f"{preamble}\n{imports}\n\n{code}\n\n{test_cases_str}\n\n{test_runner}"


def _parse_results(result: subprocess.CompletedProcess, total_tests: int, elapsed: float) -> ExecutionResult:
    """Parse the legacy runner's per-test details and final count."""
    details = []
    passed_count = 0
    summary = None
    for line in result.stdout.splitlines():
        if line.startswith(("PASS:", "FAIL:", "ERROR:")):
            details.append(line)
            passed_count += line.startswith("PASS:")
        elif line.startswith("RESULT:"):
            match = re.fullmatch(r"RESULT:\s*(\d+)/(\d+)\s*", line)
            if match:
                summary = match.groups()
    if summary:
        passed_count, total_tests = map(int, summary)
    elif not passed_count and result.returncode:
        error = result.stderr or result.stdout or "Unknown error"
        return ExecutionResult(False, total_tests, 0, elapsed, error[:500], classify_error(error))

    passed = passed_count == total_tests and total_tests > 0
    error = result.stderr if not passed else None
    error_type = classify_error(error) if error else None
    if not passed and (summary or passed_count) and not error:
        error_type = "assertion_error"
    return ExecutionResult(
        passed, total_tests, passed_count, elapsed, error[:500] if error else None, error_type, details
    )
