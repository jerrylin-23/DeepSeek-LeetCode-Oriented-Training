"""Ollama client for local model inference."""

import hashlib
import json
import time
from typing import Optional

try:
    import requests
except ImportError:
    requests = None

import config
from src.executor import extract_code


PROMPT_TEMPLATE_VERSION = "v2_unified_fenced"


def build_leetcode_prompt(problem_description: str, starter_code: str) -> str:
    """Build the unified LeetCode prompt matching SFT training interface instructions."""
    prompt = (
        "Complete the starter code in Python. Keep all class names, method names, "
        "and parameter names unchanged. Output only one ```python code block with "
        "the complete solution and no explanation.\n\n"
        f"Problem:\n{problem_description.strip()}"
    )
    if starter_code and starter_code.strip():
        prompt += f"\n\nStarter code:\n```python\n{starter_code.strip()}\n```"
    return prompt


def prompt_template_hash() -> str:
    """Stable short hash identifying the prompt template version."""
    return hashlib.sha256(PROMPT_TEMPLATE_VERSION.encode()).hexdigest()[:8]


class OllamaClient:
    """Client for interacting with local Ollama models."""

    def __init__(self, base_url: Optional[str] = None, num_ctx: int = 8192):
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

        for attempt in range(max_retries):
            try:
                start_time = time.time()
                options = {
                    "temperature": temperature,
                    "num_predict": max_new_tokens,
                    "num_ctx": self.num_ctx,
                }
                if temperature > 0:
                    options["top_p"] = top_p

                response = requests.post(
                    f"{self.base_url}/api/generate",
                    json={
                        "model": model,
                        "prompt": prompt,
                        "stream": False,
                        "options": options,
                    },
                    timeout=config.GENERATION_TIMEOUT,
                )
                response.raise_for_status()

                response_time = time.time() - start_time
                result = response.json()
                raw_text = result.get("response", "")
                self.last_meta = {
                    "stop_reason": result.get("done_reason"),
                    "prompt_tokens": result.get("prompt_eval_count"),
                    "generated_tokens": result.get("eval_count"),
                    "num_ctx": self.num_ctx,
                    "prompt_hash": prompt_template_hash(),
                }
                code = extract_code(raw_text, entry_point=entry_point, starter_code=starter_code)
                return code, response_time

            except requests.exceptions.Timeout:
                if attempt < max_retries - 1:
                    print(f"Timeout on attempt {attempt + 1}. Retrying...")
                else:
                    raise
            except Exception as e:
                if attempt < max_retries - 1:
                    print(f"Attempt {attempt + 1} failed: {e}. Retrying...")
                    time.sleep(2)
                else:
                    raise

        return "", 0.0

    def _build_prompt(self, problem_description: str, starter_code: str) -> str:
        """Build the prompt matching DeepSeek-Coder base SFT formatting (`### Instruction` / `### Response`)."""
        user_content = build_leetcode_prompt(problem_description, starter_code)
        return f"### Instruction:\n{user_content}\n\n### Response:\n```python\n"


def ensure_models_available(models: list[str], client: Optional[OllamaClient] = None):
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
