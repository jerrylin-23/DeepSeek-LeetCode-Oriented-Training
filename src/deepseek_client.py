"""DeepSeek API client for code generation."""

from __future__ import annotations

import re
import time

from openai import OpenAI

import config
from src.generation import generate_with_retry


class DeepSeekClient:
    def __init__(self, api_key: str | None = None, base_url: str | None = None):
        self.api_key = api_key or config.DEEPSEEK_API_KEY
        self.base_url = base_url or config.DEEPSEEK_BASE_URL

        if not self.api_key:
            raise ValueError(
                "DeepSeek API key not found. Set DEEPSEEK_API_KEY environment variable "
                "or pass api_key parameter."
            )

        self.client = OpenAI(
            api_key=self.api_key,
            base_url=self.base_url
        )

    def generate_solution(
        self,
        problem_description: str,
        starter_code: str,
        model: str = "deepseek-chat",
        max_retries: int = config.MAX_RETRIES
    ) -> tuple[str, float]:
        messages = [
            {
                "role": "system",
                "content": (
                    "You are an expert Python programmer. "
                    "Solve the given LeetCode problem. "
                    "Return ONLY the complete solution code, no explanations. "
                    "The code should be a complete, working solution "
                    "that can be executed directly."
                ),
            },
            {"role": "user", "content": self._build_prompt(problem_description, starter_code)},
        ]

        def generate():
            start = time.perf_counter()
            response = self.client.chat.completions.create(
                model=model, messages=messages, temperature=0.0, max_tokens=2048,
            )
            elapsed = time.perf_counter() - start
            return self._extract_code(response.choices[0].message.content), elapsed

        return generate_with_retry(generate, max_retries)

    def _build_prompt(self, problem_description: str, starter_code: str) -> str:
        return f"""Solve this LeetCode problem in Python:

## Problem
{problem_description}

## Starter Code
```python
{starter_code}
```

Provide a complete, working Python solution. Return only the code, no explanations."""

    def _extract_code(self, response: str) -> str:
        text = response or ""
        # The API client ranks raw blocks before stripping whitespace.
        blocks = re.finditer(r"```(?:python)?\n?(.*?)```", text, re.DOTALL)
        return max((match[1] for match in blocks), key=len, default=text).strip()
