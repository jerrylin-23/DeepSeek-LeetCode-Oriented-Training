"""Ollama client for local model inference."""

from __future__ import annotations

import json
import time

try:
    import requests
except ImportError:
    requests = None

import config
from src.executor import extract_code
from src.generation import (
    PROMPT_TEMPLATE_VERSION,
    build_leetcode_prompt,
    generate_with_retry,
    prompt_template_hash,
)
from training.train_sft import format_base_prompt

__all__ = [
    "PROMPT_TEMPLATE_VERSION", "OllamaClient", "build_leetcode_prompt",
    "ensure_models_available", "prompt_template_hash",
]


class OllamaClient:
    def __init__(self, base_url: str | None = None, num_ctx: int = 8192):
        if requests is None:
            raise ImportError("Install `requests` (`pip install -r requirements.txt`) to use OllamaClient.")
        self.base_url = base_url or config.OLLAMA_BASE_URL
        self.num_ctx = num_ctx
        self.last_meta: dict = {}
        self._verify_connection()

    def _verify_connection(self):
        """Verify Ollama is running."""
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            response.raise_for_status()
        except requests.exceptions.ConnectionError:
            raise ConnectionError(
                f"Cannot connect to Ollama at {self.base_url}. "
                "Make sure Ollama is running: `ollama serve`"
            )

    def list_models(self) -> list[str]:
        """List available models."""
        response = requests.get(f"{self.base_url}/api/tags")
        response.raise_for_status()
        return [m["name"] for m in response.json().get("models", [])]

    def pull_model(self, model: str) -> bool:
        """Pull a model if not already available."""
        print(f"Pulling model {model}... (this may take a while)")
        response = requests.post(
            f"{self.base_url}/api/pull",
            json={"name": model},
            stream=True,
            timeout=600,
        )
        for line in response.iter_lines():
            if line:
                data = json.loads(line)
                if "status" in data:
                    print(f"  {data['status']}", end="\r")
        print(f"\nModel {model} ready")
        return True

    def generate_solution(
        self,
        problem_description: str,
        starter_code: str,
        model: str = "deepseek-coder:6.7b-instruct",
        max_retries: int = config.MAX_RETRIES,
        temperature: float = 0.0,
        top_p: float = 0.95,
        max_new_tokens: int = 2048,
        entry_point: str = "",
    ) -> tuple[str, float]:
        """Generate a Python solution for a LeetCode problem via Ollama."""
        prompt = self._build_prompt(problem_description, starter_code)

        options = {
            "temperature": temperature,
            "num_predict": max_new_tokens,
            "num_ctx": self.num_ctx,
        }
        if temperature > 0:
            options["top_p"] = top_p
        payload = {"model": model, "prompt": prompt, "stream": False, "options": options}

        def generate():
            start = time.perf_counter()
            response = requests.post(
                f"{self.base_url}/api/generate", json=payload, timeout=config.GENERATION_TIMEOUT,
            )
            response.raise_for_status()
            elapsed = time.perf_counter() - start
            result = response.json()
            self.last_meta = {
                "stop_reason": result.get("done_reason"),
                "prompt_tokens": result.get("prompt_eval_count"),
                "generated_tokens": result.get("eval_count"),
                "num_ctx": self.num_ctx,
                "prompt_hash": prompt_template_hash(),
            }
            return extract_code(result.get("response", ""), entry_point, starter_code), elapsed

        return generate_with_retry(generate, max_retries, timeout_error=requests.exceptions.Timeout)

    def _build_prompt(self, problem_description: str, starter_code: str) -> str:
        return format_base_prompt(build_leetcode_prompt(problem_description, starter_code))


def ensure_models_available(models: list[str], client: OllamaClient | None = None):
    """Ensure all required models are available in Ollama."""
    if client is None:
        client = OllamaClient()

    available = client.list_models()
    for model in models:
        model_name = model.split(":")[0]
        if not any(model_name in m for m in available):
            print(f"Model {model} not found. Pulling...")
            client.pull_model(model)
        else:
            print(f"Model {model} available")
