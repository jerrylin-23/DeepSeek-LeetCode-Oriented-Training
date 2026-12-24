"""Automated verification tests for Question Gauntlet training & benchmark pipeline."""

from __future__ import annotations

import json
import random
import unittest
from pathlib import Path

from azure.prepare_training_data import (
    candidate_solutions,
    containment,
    format_examples_for_row,
    jaccard,
    normalize_and_validate_python,
    sample_stratified_by_difficulty,
    shingles,
    stratified_train_val_split,
)
from src.benchmark import unbiased_pass_at_k
from src.dataset import load_benchmark_split
from src.executor import execute_code, extract_code
from training.train_sft import (
    DEFAULT_BASE_MODEL,
    PROFILES,
    configure_tokenizer_pad_token,
    detect_gpu_profile,
    encode_completion_only,
    format_base_model_pair,
    verify_encoded_samples,
)


class _TokResult:
    def __init__(self, ids: list[int]):
        self.input_ids = ids


class _MockQwenTokenizer:
    """Minimal Qwen2.5-like tokenizer with distinct pad (<|endoftext|>) and eos (<|im_end|>)."""

    def __init__(self, bad_same_pad: bool = False):
        self.eos_token = "<|im_end|>"
        self.eos_token_id = 151645
        self.pad_token = "<|im_end|>" if bad_same_pad else "<|endoftext|>"
        self.pad_token_id = 151645 if bad_same_pad else 151643
        self.chat_template = "qwen"
        self._vocab: dict[str, int] = {"<|endoftext|>": 151643, "<|im_end|>": 151645}
        self._inv: dict[int, str] = {151643: "<|endoftext|>", 151645: "<|im_end|>"}
        self._next_id = 100

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        parts = []
        for m in messages:
            parts.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n")
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n")
        return "".join(parts)

    def __call__(self, text: str, add_special_tokens: bool = False):
        # Split <|im_end|> explicitly so it maps to eos_token_id.
        chunks = text.replace("<|im_end|>", " <|im_end|> ").split()
        ids = []
        for tok in chunks:
            if tok not in self._vocab:
                self._vocab[tok] = self._next_id
                self._inv[self._next_id] = tok
                self._next_id += 1
            ids.append(self._vocab[tok])
        return _TokResult(ids)

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        out = []
        for tid in ids:
            tok = self._inv.get(tid, f"<{tid}>")
            if skip_special_tokens and tok in ("<|im_end|>", "<|endoftext|>"):
                continue
            out.append(tok)
        return " ".join(out)


class _MockDeepSeekBaseTokenizer:
    """Minimal DeepSeek-Coder-6.7B-Base tokenizer (no chat_template, pad initially == eos, built-in <pad> 32018)."""

    def __init__(self):
        self.bos_token = "<｜begin▁of▁sentence｜>"
        self.bos_token_id = 32013
        self.eos_token = "<｜end▁of▁sentence｜>"
        self.eos_token_id = 32014
        self._pad_token = "<｜end▁of▁sentence｜>"  # Matches HF tokenizer_config.json default!
        self.chat_template = None
        self._vocab: dict[str, int] = {
            "<｜begin▁of▁sentence｜>": 32013,
            "<｜end▁of▁sentence｜>": 32014,
            "<pad>": 32018,
        }
        self._inv: dict[int, str] = {v: k for k, v in self._vocab.items()}
        self._next_id = 100

    @property
    def pad_token(self) -> str:
        return self._pad_token

    @pad_token.setter
    def pad_token(self, val: str) -> None:
        self._pad_token = val

    @property
    def pad_token_id(self) -> int:
        return self._vocab[self._pad_token]

    def get_vocab(self) -> dict[str, int]:
        return dict(self._vocab)

    def add_special_tokens(self, mapping: dict[str, str]) -> int:
        raise AssertionError("Should use built-in <pad> (32018) instead of resizing vocab!")

    def __call__(self, text: str, add_special_tokens: bool = False):
        for tok in ("<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>"):
            text = text.replace(tok, f" {tok} ")
        ids = []
        for chunk in text.split():
            if chunk not in self._vocab:
                self._vocab[chunk] = self._next_id
                self._inv[self._next_id] = chunk
                self._next_id += 1
            ids.append(self._vocab[chunk])
        return _TokResult(ids)

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        out = []
        for tid in ids:
            tok = self._inv.get(tid, f"<{tid}>")
            if skip_special_tokens and tid in (32013, 32014, 32018):
                continue
            out.append(tok)
        return " ".join(out)


class TestDataPreparation(unittest.TestCase):
    def test_candidate_solutions_unwraps_json_string_list(self):
        sol1 = "def solve(nums):\n    return sum(nums)\n"
        sol2 = "def solve(nums):\n    total = 0\n    for x in nums:\n        total += x\n    return total\n"
        encoded = json.dumps([sol1, sol2])
        unwrapped = candidate_solutions(encoded)
        self.assertEqual(len(unwrapped), 2)
        self.assertEqual(unwrapped[0], sol1.strip())
        self.assertFalse(unwrapped[0].startswith("["))

    def test_normalize_and_validate_python_fixes_tabs_and_rejects_corrupt_targets(self):
        tabbed = "def f(x):\n\tif x > 0:\n\t\treturn x * 2\n\treturn 0\n"
        cleaned = normalize_and_validate_python(tabbed)
        self.assertIsNotNone(cleaned)
        self.assertNotIn("\t", cleaned)

        # Bare JSON list string (the P0 TACO bug) must be rejected.
        corrupt_json_list = json.dumps(["def f(x):\n    return x\n", "def g(x):\n    return x + 1\n"])
        self.assertIsNone(normalize_and_validate_python(corrupt_json_list))

        # Python 2 print statement must be rejected.
        py2 = 'for i in xrange(10):\n    print i\n'
        self.assertIsNone(normalize_and_validate_python(py2))

    def test_format_examples_interfaces_and_unified_fences(self):
        stdin_row = {
            "_dataset_source": "taco_verified",
            "question": "Read two integers and print their sum.",
            "solutions": json.dumps(["a, b = map(int, input().split())\nprint(a + b)\n"]),
            "difficulty": "MEDIUM",
            "input_output": json.dumps({"inputs": ["1 2\n"], "outputs": ["3\n"]}),
        }
        exs = format_examples_for_row(stdin_row)
        self.assertEqual(len(exs), 1)
        self.assertIn("standard input", exs[0]["messages"][0]["content"])
        self.assertTrue(exs[0]["messages"][1]["content"].startswith("```python\n"))
        self.assertTrue(exs[0]["messages"][1]["content"].endswith("\n```"))
        self.assertEqual(exs[0]["interface"], "stdin_stdout")

        fn_row = {
            "_dataset_source": "taco_verified",
            "question": "Implement helper function add_nums.",
            "solutions": ["def add_nums(a, b):\n    return a + b\n"],
            "difficulty": "MEDIUM_HARD",
            "input_output": json.dumps({"fn_name": "add_nums"}),
        }
        fn_exs = format_examples_for_row(fn_row)
        self.assertIn("`add_nums`", fn_exs[0]["messages"][0]["content"])
        self.assertEqual(fn_exs[0]["interface"], "function")

        starter_row = {
            "_dataset_source": "leetcode_pre2024",
            "problem_description": "Given nums, return sum.",
            "starter_code": "class Solution:\n    def total(self, nums: List[int]) -> int:\n",
            "completion": "class Solution:\n    def total(self, nums: List[int]) -> int:\n        return sum(nums)\n",
            "difficulty": "Medium",
        }
        lc_exs = format_examples_for_row(starter_row)
        self.assertIn("Complete the starter code", lc_exs[0]["messages"][0]["content"])
        self.assertEqual(lc_exs[0]["interface"], "starter_code")

    def test_difficulty_stratification_and_containment(self):
        rng = random.Random(42)
        rows = (
            [{"difficulty": "EASY", "source": "taco_verified", "id": i} for i in range(100)]
            + [{"difficulty": "MEDIUM", "source": "taco_verified", "id": i} for i in range(100)]
            + [{"difficulty": "MEDIUM_HARD", "source": "taco_verified", "id": i} for i in range(100)]
            + [{"difficulty": "HARD", "source": "taco_verified", "id": i} for i in range(100)]
        )
        sampled = sample_stratified_by_difficulty(
            rows,
            limit=100,
            weights={"EASY": 0.20, "MEDIUM": 0.35, "MEDIUM_HARD": 0.30, "HARD": 0.15},
            rng=rng,
        )
        counts = {d: sum(1 for r in sampled if r["difficulty"] == d) for d in ["EASY", "MEDIUM", "MEDIUM_HARD", "HARD"]}
        self.assertEqual(counts, {"EASY": 20, "MEDIUM": 35, "MEDIUM_HARD": 30, "HARD": 15})

        train, val = stratified_train_val_split(sampled, validation_size=10, rng=rng)
        self.assertEqual(len(val), 10)
        self.assertEqual(len(train), 90)

        short_q = "given an array of integers return two indices that sum to target value"
        long_q = "extra story intro words here " + short_q + " plus more extra constraints and examples at the end"
        self.assertLess(jaccard(shingles(short_q), shingles(long_q)), 0.45)
        self.assertGreaterEqual(containment(shingles(short_q), shingles(long_q)), 0.50)


class TestSFTMasking(unittest.TestCase):
    def test_completion_only_masking_and_eos_preserved(self):
        tok = _MockQwenTokenizer(bad_same_pad=False)
        messages = [
            {"role": "user", "content": "Write a Python function to add two numbers."},
            {"role": "assistant", "content": "```python\ndef add(a, b):\n    return a + b\n```"},
        ]
        encoded = encode_completion_only(messages, tok, max_seq_length=256)
        self.assertIsNotNone(encoded)
        encoded["source"] = "taco_verified"

        labels = encoded["labels"]
        self.assertEqual(labels[: encoded["prompt_tokens"]], [-100] * encoded["prompt_tokens"])
        self.assertEqual(labels[-1], tok.eos_token_id)
        loss_map = verify_encoded_samples([encoded], tok, samples_per_source=1)
        self.assertGreater(loss_map["taco_verified"], 0)

        # Over-length row must be dropped cleanly instead of clipping EOS.
        self.assertIsNone(encode_completion_only(messages, tok, max_seq_length=5))

        # Guard must fail if pad_token_id == eos_token_id.
        bad_tok = _MockQwenTokenizer(bad_same_pad=True)
        with self.assertRaises(RuntimeError):
            verify_encoded_samples([encoded], bad_tok, samples_per_source=1)

    def test_deepseek_base_tokenizer_and_prompt_masking(self):
        self.assertEqual(DEFAULT_BASE_MODEL, "deepseek-ai/deepseek-coder-6.7b-base")
        self.assertEqual(PROFILES["colab_t4"]["model"], DEFAULT_BASE_MODEL)
        self.assertFalse(PROFILES["a100_40gb"]["load_in_4bit"])

        tok = _MockDeepSeekBaseTokenizer()
        self.assertEqual(tok.pad_token_id, tok.eos_token_id)  # Initially both 32014
        chosen_pad = configure_tokenizer_pad_token(tok)
        self.assertEqual(chosen_pad, "<pad>")
        self.assertEqual(tok.pad_token_id, 32018)
        self.assertNotEqual(tok.pad_token_id, tok.eos_token_id)

        p_str, a_str = format_base_model_pair(
            "Complete the starter code.",
            "```python\nclass Solution:\n    def f(self): return 1\n```",
            bos_token=tok.bos_token,
            eos_token=tok.eos_token,
        )
        self.assertTrue(p_str.startswith("<｜begin▁of▁sentence｜>### Instruction:\n"))
        self.assertTrue(p_str.endswith("### Response:\n```python\n"))
        self.assertTrue(a_str.startswith("class Solution:"))
        self.assertTrue(a_str.endswith("\n```<｜end▁of▁sentence｜>"))

        messages = [
            {"role": "user", "content": "Complete the starter code."},
            {"role": "assistant", "content": "```python\nclass Solution:\n    def f(self): return 1\n```"},
        ]
        encoded = encode_completion_only(messages, tok, max_seq_length=256)
        self.assertIsNotNone(encoded)
        encoded["source"] = "taco_verified"
        self.assertEqual(encoded["input_ids"][0], 32013)  # BOS token
        self.assertEqual(encoded["labels"][0], -100)      # Prompt masked
        self.assertEqual(encoded["labels"][-1], 32014)    # EOS unmasked
        loss_map = verify_encoded_samples([encoded], tok, samples_per_source=1)
        self.assertGreater(loss_map["taco_verified"], 0)

    def test_gpu_profile_detection(self):
        self.assertEqual(detect_gpu_profile(15.0), "colab_t4")
        self.assertEqual(detect_gpu_profile(22.5), "colab_l4")
        self.assertEqual(detect_gpu_profile(40.0), "a100_40gb")
        self.assertEqual(detect_gpu_profile(80.0), "a100_80gb")


class TestExecutorAndSplits(unittest.TestCase):
    def test_extract_code_strips_special_tokens_and_picks_entry_point_block(self):
        raw = (
            "<｜begin▁of▁sentence｜>Here is a long naive helper:\n"
            "```python\n"
            "def wrong_helper(x):\n"
            "    # very long comment padding padding padding padding padding padding\n"
            "    return x\n"
            "```\n"
            "Now the real solution:\n"
            "```python\n"
            "class Solution:\n"
            "    def twoSum(self, nums, target):\n"
            "        return [0, 1]\n"
            "```<|im_end|>"
        )
        extracted = extract_code(raw, entry_point="Solution().twoSum")
        self.assertIn("def twoSum", extracted)
        self.assertNotIn("<|im_end|>", extracted)
        self.assertNotIn("<｜begin▁of▁sentence｜>", extracted)

    def test_official_executor_on_previously_broken_problems_and_network_isolation(self):
        legacy = load_benchmark_split(split="legacy", problem_set_path=Path("results/problem_set.json"))
        self.assertEqual(len(legacy), 100)
        by_id = {p.id: p for p in legacy}

        for pid in ("rotate-list", "sum-root-to-leaf-numbers", "corporate-flight-bookings", "valid-sudoku"):
            p = by_id[pid]
            res = execute_code(
                code=p.solution,
                test_cases=p.test_cases,
                starter_code=p.starter_code,
                problem_prompt=p.prompt,
                test_code=p.test,
                entry_point=p.entry_point,
            )
            self.assertTrue(res.passed, f"Expected {pid} reference solution to pass, got: {res.error}")

        # Verify network access is blocked inside sandboxed execution.
        net_code = (
            "import socket\n"
            "class Solution:\n"
            "    def corpFlightBookings(self, bookings, n):\n"
            "        socket.socket()\n"
            "        return []\n"
        )
        p = by_id["corporate-flight-bookings"]
        res = execute_code(
            code=net_code,
            test_cases=p.test_cases,
            starter_code=p.starter_code,
            problem_prompt=p.prompt,
            test_code=p.test,
            entry_point=p.entry_point,
        )
        self.assertFalse(res.passed)
        self.assertIn("Network access is disabled", res.error or "")

    def test_temporal_dev_split_excludes_legacy_and_pass_at_k(self):
        legacy_ids = set(json.loads(Path("results/problem_set.json").read_text()))
        dev = load_benchmark_split(split="dev", problem_set_path=Path("results/problem_set.json"))
        self.assertGreaterEqual(len(dev), 150)
        self.assertTrue(all(p.estimated_date >= "2024-01-01" for p in dev))
        self.assertEqual(len(legacy_ids & {p.id for p in dev}), 0)

        self.assertAlmostEqual(unbiased_pass_at_k(5, 0, 1), 0.0)
        self.assertAlmostEqual(unbiased_pass_at_k(5, 5, 1), 1.0)
        self.assertAlmostEqual(unbiased_pass_at_k(5, 1, 5), 1.0)
        self.assertAlmostEqual(unbiased_pass_at_k(10, 2, 1), 0.2)


if __name__ == "__main__":
    unittest.main()
