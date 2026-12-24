"""Sandboxed code executor for running generated solutions."""

import os
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import config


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
    error: Optional[str] = None
    error_type: Optional[str] = None
    details: Optional[list] = None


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

    # Capture complete fenced blocks first.
    blocks = [
        m.strip()
        for m in re.findall(r"```(?:python|py)?\s*\n?(.*?)```", cleaned, re.DOTALL | re.IGNORECASE)
        if m.strip()
    ]

    # Also handle an unclosed trailing code fence (e.g. truncated generation).
    if not blocks:
        unclosed = re.search(r"```(?:python|py)?\s*\n(.*)", cleaned, re.DOTALL | re.IGNORECASE)
        if unclosed and unclosed.group(1).strip():
            blocks = [unclosed.group(1).strip()]

    if blocks:
        method_name = _extract_method_name(entry_point, starter_code)
        if method_name:
            method_matches = [
                b for b in blocks
                if re.search(rf"\bdef\s+{re.escape(method_name)}\s*\(", b)
            ]
            if method_matches:
                # Prefer the last block containing the method (often the final refined solution).
                return method_matches[-1]
        solution_matches = [b for b in blocks if "class Solution" in b]
        if solution_matches:
            return solution_matches[-1]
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

    func_name = _extract_method_name(starter_code=starter_code)
    if not func_name:
        return code

    if f"def {func_name}" in code or "def " in code:
        gen_func_match = re.search(r"def\s+\w+\s*\([^)]*\).*?:", code, re.DOTALL)
        if gen_func_match:
            func_code = code[gen_func_match.start():]
            indented = "\n".join(
                ("    " + line if line.strip() else "") for line in func_code.splitlines()
            )
            return f"class Solution:\n{indented}"

    if starter_code:
        wrapped = starter_code.rstrip()
        if wrapped.endswith(":"):
            lines = code.strip().splitlines()
            indented = "\n".join("        " + line for line in lines)
            return f"{wrapped}\n{indented}"

    return code


def classify_error(error_text: Optional[str]) -> Optional[str]:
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


def _count_assertions(test_code: str) -> int:
    """Count top-level assert statements inside official check(candidate)."""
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

    start_time = time.time()
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
            f.write(script)
            temp_path = f.name

        clean_env = {
            "PATH": os.environ.get("PATH", ""),
            "PYTHONNOUSERSITE": "0",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        result = subprocess.run(
            [sys.executable, temp_path],
            capture_output=True,
            text=True,
            timeout=timeout,
            env=clean_env,
        )
        execution_time = time.time() - start_time
        Path(temp_path).unlink(missing_ok=True)

        if result.returncode == 0:
            return ExecutionResult(
                passed=True,
                total_tests=total_asserts,
                passed_tests=total_asserts,
                execution_time=execution_time,
                error=None,
                error_type=None,
            )

        raw_err = (result.stderr or result.stdout or f"Process exited with code {result.returncode}").strip()
        err_lines = [line for line in raw_err.splitlines() if line.strip()]
        short_err = err_lines[-1][:500] if err_lines else raw_err[:500]
        return ExecutionResult(
            passed=False,
            total_tests=total_asserts,
            passed_tests=0,
            execution_time=execution_time,
            error=short_err,
            error_type=classify_error(raw_err),
            details=err_lines[-5:],
        )

    except subprocess.TimeoutExpired:
        execution_time = time.time() - start_time
        if temp_path:
            Path(temp_path).unlink(missing_ok=True)
        return ExecutionResult(
            passed=False,
            total_tests=total_asserts,
            passed_tests=0,
            execution_time=execution_time,
            error=f"Timeout after {timeout} seconds",
            error_type="timeout",
        )
    except Exception as e:
        execution_time = time.time() - start_time
        if temp_path:
            Path(temp_path).unlink(missing_ok=True)
        err = str(e)[:500]
        return ExecutionResult(
            passed=False,
            total_tests=total_asserts,
            passed_tests=0,
            execution_time=execution_time,
            error=err,
            error_type=classify_error(err),
        )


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

    start_time = time.time()
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
            f.write(test_script)
            temp_path = f.name

        result = subprocess.run(
            [sys.executable, temp_path],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        execution_time = time.time() - start_time
        Path(temp_path).unlink(missing_ok=True)

        parsed = _parse_results(result.stdout, len(test_cases), execution_time)
        if parsed.passed_tests > 0 or "RESULT:" in result.stdout:
            if result.stderr and not parsed.passed:
                parsed.error = result.stderr[:500]
                parsed.error_type = classify_error(result.stderr)
            elif not parsed.passed and not parsed.error_type:
                parsed.error_type = "assertion_error"
            return parsed

        if result.returncode != 0:
            error_msg = result.stderr or result.stdout or "Unknown error"
            return ExecutionResult(
                passed=False,
                total_tests=len(test_cases),
                passed_tests=0,
                execution_time=execution_time,
                error=error_msg[:500],
                error_type=classify_error(error_msg),
            )
        return parsed

    except subprocess.TimeoutExpired:
        execution_time = time.time() - start_time
        if temp_path:
            Path(temp_path).unlink(missing_ok=True)
        return ExecutionResult(
            passed=False,
            total_tests=len(test_cases),
            passed_tests=0,
            execution_time=execution_time,
            error=f"Timeout after {timeout} seconds",
            error_type="timeout",
        )
    except Exception as e:
        execution_time = time.time() - start_time
        if temp_path:
            Path(temp_path).unlink(missing_ok=True)
        err = str(e)[:500]
        return ExecutionResult(
            passed=False,
            total_tests=len(test_cases),
            passed_tests=0,
            execution_time=execution_time,
            error=err,
            error_type=classify_error(err),
        )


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
        try:
            if run_single_test(test):
                passed += 1
                print(f"PASS: Test {{i+1}}")
            else:
                print(f"FAIL: Test {{i+1}}")
        except Exception as e:
            print(f"ERROR: Test {{i+1}}: {{e}}")
    print(f"RESULT: {{passed}}/{{total}}")
    return passed == total

def run_single_test(test):
    inp = test.get('input', '')
    expected = test.get('expected', '')
    try:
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
                param_names = list(sig.parameters.keys())
                args = [args_dict.get(p) for p in param_names if p in args_dict]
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

    test_cases_str = f"TEST_CASES = {repr(test_cases)}"
    return f"{preamble}\n{imports}\n\n{code}\n\n{test_cases_str}\n\n{test_runner}"


def _parse_results(output: str, total_tests: int, execution_time: float) -> ExecutionResult:
    """Parse legacy test runner output."""
    lines = output.strip().split("\n")
    passed_count = sum(1 for line in lines if line.startswith("PASS:"))
    for line in lines:
        if line.startswith("RESULT:"):
            try:
                parts = line.split(":")[1].strip().split("/")
                passed_count = int(parts[0])
                total_tests = int(parts[1])
            except Exception:
                pass
    return ExecutionResult(
        passed=passed_count == total_tests and total_tests > 0,
        total_tests=total_tests,
        passed_tests=passed_count,
        execution_time=execution_time,
        details=[line for line in lines if line.startswith(("PASS:", "FAIL:", "ERROR:"))],
    )
