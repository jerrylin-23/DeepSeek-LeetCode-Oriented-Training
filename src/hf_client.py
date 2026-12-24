"""Hugging Face / PEFT GPU client for running benchmarks directly on Colab or Azure."""

from __future__ import annotations

import time
from contextlib import nullcontext
from pathlib import Path
from typing import Optional

from src.executor import extract_code
from src.ollama_client import build_leetcode_prompt, prompt_template_hash
from training.train_sft import configure_tokenizer_pad_token, format_base_model_pair


def build_plan_prompt(problem_description: str, starter_code: str) -> str:
    """Prompt for concise plan-then-code mode (<= 120-word plan + one ```python block)."""
    prompt = (
        "Complete the starter code in Python. Keep all class names, method names, "
        "and parameter names unchanged. First write a concise plan (under 120 words) "
        "covering the key invariant, algorithm, complexity, and edge cases. "
        "Then output one ```python code block with the complete solution.\n\n"
        f"Problem:\n{problem_description.strip()}"
    )
    if starter_code and starter_code.strip():
        prompt += f"\n\nStarter code:\n```python\n{starter_code.strip()}\n```"
    return prompt


class HFClient:
    """Local GPU inference client supporting base models (DeepSeek/Qwen) and LoRA adapters."""

    def __init__(
        self,
        model_id: str,
        adapter_path: Optional[str] = None,
        load_in_4bit: Optional[bool] = None,
        token: Optional[str] = None,
        plan_mode: bool = False,
    ):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self.model_id = model_id
        self.adapter_path = str(adapter_path) if adapter_path else None
        self.plan_mode = plan_mode
        self.last_meta: dict = {}

        if not torch.cuda.is_available():
            raise RuntimeError("HFClient requires a CUDA GPU (for example Colab T4/L4/A100 or Azure GPU).")

        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        use_bf16 = torch.cuda.is_bf16_supported()
        compute_dtype = torch.bfloat16 if use_bf16 else torch.float16

        if load_in_4bit is None:
            is_14b = "14b" in model_id.lower()
            load_in_4bit = (is_14b and vram_gb < 45) or (not is_14b and vram_gb < 20)
        self.load_in_4bit = bool(load_in_4bit)

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_id,
            token=token,
            trust_remote_code=True,
        )
        configure_tokenizer_pad_token(self.tokenizer)
        self.tokenizer.padding_side = "left"
        self.has_chat_template = bool(getattr(self.tokenizer, "chat_template", None))

        model_kwargs: dict = {
            "torch_dtype": compute_dtype,
            "device_map": "auto",
            "token": token,
            "trust_remote_code": True,
        }
        if self.load_in_4bit:
            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=compute_dtype,
                bnb_4bit_use_double_quant=True,
            )

        print(
            f"Loading {model_id} on {torch.cuda.get_device_name(0)} "
            f"({vram_gb:.1f} GB VRAM, dtype={compute_dtype}, 4bit={self.load_in_4bit}, "
            f"chat_template={self.has_chat_template})..."
        )
        base_model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)

        if self.adapter_path:
            from peft import PeftModel

            adapter_dir = Path(self.adapter_path)
            if not adapter_dir.exists():
                raise FileNotFoundError(f"LoRA adapter directory not found: {adapter_dir}")
            print(f"Attaching LoRA adapter from {adapter_dir}...")
            self.model = PeftModel.from_pretrained(base_model, str(adapter_dir))
            self.has_adapter = True
        else:
            self.model = base_model
            self.has_adapter = False

        self.model.eval()
        self.eos_token_ids = self._collect_eos_ids()

    def _collect_eos_ids(self) -> list[int]:
        ids: list[int] = []
        if self.tokenizer.eos_token_id is not None:
            ids.append(int(self.tokenizer.eos_token_id))
        for tok in ("<｜end▁of▁sentence｜>", "<|EOT|>", "<|im_end|>", "<|endoftext|>"):
            tid = self.tokenizer.convert_tokens_to_ids(tok)
            if isinstance(tid, int) and tid >= 0 and tid != self.tokenizer.pad_token_id and tid not in ids:
                ids.append(tid)
        return ids or [self.tokenizer.pad_token_id]

    def _format_prompt(self, problem_description: str, starter_code: str) -> str:
        user_content = (
            build_plan_prompt(problem_description, starter_code)
            if self.plan_mode
            else build_leetcode_prompt(problem_description, starter_code)
        )
        if self.has_chat_template:
            messages = [{"role": "user", "content": user_content}]
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        bos = getattr(self.tokenizer, "bos_token", None) or ""
        prompt_text, _ = format_base_model_pair(user_content, "", bos_token=bos, eos_token="")
        return prompt_text

    def generate_samples(
        self,
        problem_description: str,
        starter_code: str,
        num_samples: int = 1,
        temperature: float = 0.0,
        top_p: float = 0.95,
        max_new_tokens: int = 2048,
        entry_point: str = "",
        use_adapter: bool = True,
    ) -> tuple[list[str], float, dict]:
        """Generate `num_samples` Python candidates using the loaded GPU model."""
        import torch

        prompt = self._format_prompt(problem_description, starter_code)
        # Do not double-add BOS since _format_prompt already includes bos_token for base models.
        inputs = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(self.model.device)
        prompt_len = int(inputs["input_ids"].shape[1])

        do_sample = num_samples > 1 or temperature > 0.0
        gen_kwargs = {
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "num_return_sequences": num_samples,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.eos_token_ids,
        }
        if do_sample:
            gen_kwargs["temperature"] = max(temperature, 0.2)
            gen_kwargs["top_p"] = top_p

        ctx = (
            self.model.disable_adapter()
            if (self.has_adapter and not use_adapter)
            else nullcontext()
        )

        start = time.time()
        with torch.inference_mode(), ctx:
            outputs = self.model.generate(**inputs, **gen_kwargs)
        elapsed = time.time() - start

        codes: list[str] = []
        gen_token_counts: list[int] = []
        stop_reasons: list[str] = []

        for seq in outputs:
            gen_ids = seq[prompt_len:]
            n_toks = int(gen_ids.shape[0])
            gen_token_counts.append(n_toks)
            ended_with_eos = n_toks > 0 and int(gen_ids[-1].item()) in self.eos_token_ids
            stop_reasons.append("eos" if ended_with_eos else "length")
            raw_text = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
            # Base-model prompt opened ```python\n, so truncate at the closing ``` fence cleanly.
            if not self.has_chat_template and "```" in raw_text:
                raw_text = raw_text.split("```", 1)[0]
            codes.append(
                extract_code(raw_text, entry_point=entry_point, starter_code=starter_code)
            )

        meta = {
            "prompt_tokens": prompt_len,
            "generated_tokens": int(sum(gen_token_counts) / max(len(gen_token_counts), 1)),
            "stop_reason": stop_reasons[0] if stop_reasons else None,
            "prompt_hash": prompt_template_hash(),
            "use_adapter": bool(self.has_adapter and use_adapter),
            "load_in_4bit": self.load_in_4bit,
            "plan_mode": self.plan_mode,
        }
        self.last_meta = meta
        return codes, elapsed, meta

    def generate_solution(
        self,
        problem_description: str,
        starter_code: str,
        model: str = "",
        temperature: float = 0.0,
        top_p: float = 0.95,
        max_new_tokens: int = 2048,
        entry_point: str = "",
        use_adapter: bool = True,
    ) -> tuple[str, float]:
        """Single-solution API compatible with OllamaClient."""
        samples, elapsed, _ = self.generate_samples(
            problem_description=problem_description,
            starter_code=starter_code,
            num_samples=1,
            temperature=temperature,
            top_p=top_p,
            max_new_tokens=max_new_tokens,
            entry_point=entry_point,
            use_adapter=use_adapter,
        )
        return (samples[0] if samples else ""), elapsed
