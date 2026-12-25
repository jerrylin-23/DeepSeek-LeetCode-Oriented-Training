"""Hugging Face / PEFT GPU client for running benchmarks directly on Colab or Azure."""

from __future__ import annotations

import time
from contextlib import nullcontext
from pathlib import Path

from src.executor import extract_code
from src.generation import build_leetcode_prompt, prompt_template_hash
from training.train_sft import (
    configure_tokenizer_pad_token,
    format_base_prompt,
    model_load_kwargs,
)


def build_plan_prompt(problem_description: str, starter_code: str) -> str:
    return build_leetcode_prompt(problem_description, starter_code, plan=True)


class HFClient:
    """Local GPU inference client supporting base models (DeepSeek/Qwen) and LoRA adapters."""

    def __init__(
        self,
        model_id: str,
        adapter_path: str | None = None,
        load_in_4bit: bool | None = None,
        token: str | None = None,
        plan_mode: bool = False,
    ):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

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

        if self.adapter_path and not Path(self.adapter_path).exists():
            raise FileNotFoundError(f"LoRA adapter directory not found: {self.adapter_path}")

        print(
            f"Loading {model_id} on {torch.cuda.get_device_name(0)} "
            f"({vram_gb:.1f} GB VRAM, dtype={compute_dtype}, 4bit={self.load_in_4bit}, "
            f"chat_template={self.has_chat_template})..."
        )
        base_model = AutoModelForCausalLM.from_pretrained(
            model_id, **model_load_kwargs(compute_dtype, token, self.load_in_4bit)
        )

        if self.adapter_path:
            from peft import PeftModel

            print(f"Attaching LoRA adapter from {self.adapter_path}...")
            self.model = PeftModel.from_pretrained(base_model, self.adapter_path)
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
        return format_base_prompt(user_content, bos_token=bos)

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

        start = time.perf_counter()
        with torch.inference_mode(), ctx:
            outputs = self.model.generate(**inputs, **gen_kwargs)
        elapsed = time.perf_counter() - start

        codes: list[str] = []
        # Transfer the batch once, including the first sequence's stop token.
        generated = outputs[:, prompt_len:].tolist()
        first = generated[0] if generated else []
        stop_reason = "eos" if first and first[-1] in self.eos_token_ids else "length"
        for gen_ids in generated:
            raw_text = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
            # Base-model prompt opened ```python\n, so truncate at the closing ``` fence cleanly.
            if not self.has_chat_template and "```" in raw_text:
                raw_text = raw_text.split("```", 1)[0]
            codes.append(
                extract_code(raw_text, entry_point=entry_point, starter_code=starter_code)
            )

        meta = {
            "prompt_tokens": prompt_len,
            "generated_tokens": len(first),
            "stop_reason": stop_reason if generated else None,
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
