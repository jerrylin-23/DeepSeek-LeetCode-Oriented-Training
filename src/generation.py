"""Shared prompt, response and retry handling for code generation."""

from __future__ import annotations

import hashlib
import re
import time
from collections.abc import Callable

PROMPT_TEMPLATE_VERSION = "v2_unified_fenced"
_PROMPT_HASH = hashlib.sha256(PROMPT_TEMPLATE_VERSION.encode()).hexdigest()[:8]
_FENCE = re.compile(r"```(?:python|py)?\s*\n?(.*?)```", re.DOTALL | re.IGNORECASE)


def prompt_template_hash() -> str:
    return _PROMPT_HASH


def build_leetcode_prompt(problem_description: str, starter_code: str, *, plan: bool = False) -> str:
    instructions = (
        "First write a concise plan (under 120 words) "
        "covering the key invariant, algorithm, complexity, and edge cases. "
        "Then output one ```python code block with the complete solution."
        if plan
        else "Output only one ```python code block with the complete solution and no explanation."
    )
    prompt = (
        "Complete the starter code in Python. Keep all class names, method names, "
        f"and parameter names unchanged. {instructions}\n\nProblem:\n{problem_description.strip()}"
    )
    starter = (starter_code or "").strip()
    if starter:
        prompt += f"\n\nStarter code:\n```python\n{starter}\n```"
    return prompt


def python_blocks(text: str) -> list[str]:
    return [block for m in _FENCE.finditer(text) if (block := m[1].strip())]


def generate_with_retry(
    generate: Callable[[], tuple[str, float]],
    max_retries: int,
    *,
    timeout_error: type[Exception] | None = None,
) -> tuple[str, float]:
    """Ollama retries timeouts immediately. DeepSeek uses exponential backoff."""
    for attempt in range(max_retries):
        try:
            return generate()
        except Exception as exc:
            if attempt + 1 == max_retries:
                raise
            if timeout_error and isinstance(exc, timeout_error):
                print(f"Timeout on attempt {attempt + 1}. Retrying...")
                continue
            print(f"Attempt {attempt + 1} failed: {exc}. Retrying...")
            time.sleep(2 if timeout_error else 2 ** attempt)
    return "", 0.0
