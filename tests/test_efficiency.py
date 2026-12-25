"""Regression tests for incremental output, shared inference and data filtering."""

import json
import random
import sys
import unittest
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

from azure.prepare_training_data import (
    BenchmarkIndex,
    build_interface_prompt,
    containment,
    jaccard,
    verify_stdin_solution,
)
from src.benchmark import BenchmarkResult, benchmark_single, run_benchmark
from src.dataset import Problem
from src.executor import ExecutionResult, execute_code, extract_code
from src.generation import generate_with_retry
from src.hf_client import HFClient, build_plan_prompt
from src.ollama_client import OllamaClient, build_leetcode_prompt, prompt_template_hash
from src.reporter import compute_stats, generate_report
from training.train_dpo import build_pairs
from training.train_sft import (
    find_latest_checkpoint,
    format_base_model_pair,
    read_jsonl,
)


class TestData(unittest.TestCase):
    def test_index_matches_exhaustive_scan(self):
        rng = random.Random(42)
        statements = [set(rng.sample(range(30), size)) for size in range(11)]
        for protected in ([], [set()], statements):
            index = BenchmarkIndex(protected)
            for candidate in [*statements, {99}, {1, 2, 3, 4}, set(range(30))]:
                for similarity, subset in [(0.45, 0.5), (0, 1), (1, 0), (1, 1), (0.5, 1.1)]:
                    expected = any(
                        jaccard(candidate, other) >= similarity or containment(candidate, other) >= subset
                        for other in protected
                    )
                    self.assertEqual(index.matches(candidate, similarity, subset), expected)

    def test_stdin_verification_limits_cases(self):
        io_data = {"inputs": ["2\n", "3\n"], "outputs": ["4", "7"]}
        code = "print(int(input()) * 2)"
        self.assertTrue(verify_stdin_solution(code, io_data, max_tests=1))
        self.assertFalse(verify_stdin_solution(code, io_data))

    @patch("src.executor.execute_code")
    @patch("src.hf_client.HFClient")
    @patch("src.dataset.load_leetcode_dataset")
    def test_dpo_skips_duplicates_and_stops_when_pairs_are_fixed(self, load, client, execute):
        load.return_value = [Problem({
            "task_id": "sample", "estimated_date": "2023-01-01", "entry_point": "solve", "test": "check",
        })]
        codes = [f"def solve():\n    return {i}" for i in range(6)]
        client.return_value.generate_samples.return_value = ([codes[0], *codes], 1, {})
        execute.side_effect = [
            ExecutionResult(True, 1, 1, 0),
            ExecutionResult(False, 1, 0, 0, error_type="timeout"),
            ExecutionResult(False, 1, 0, 0, error_type="assertion_error"),
            ExecutionResult(True, 1, 1, 0),
            ExecutionResult(False, 1, 0, 0, error_type="assertion_error"),
        ]
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            build_pairs(SimpleNamespace(
                benchmark_ids=None, difficulties=[], seed=42, max_problems=1, num_samples=7,
                model="model", sft_adapter=None, load_in_4bit=False, no_4bit=False,
                output_dir=root, temperature=0.7,
            ))
            pairs = list(read_jsonl(root / "dpo_pairs.jsonl"))
            self.assertEqual(execute.call_count, 5)
            self.assertEqual(len(pairs), 2)
            for row, chosen, rejected in zip(pairs, [0, 3], [2, 4]):
                self.assertIn(codes[chosen], row["chosen"][0]["content"])
                self.assertIn(codes[rejected], row["rejected"][0]["content"])
                self.assertTrue(row["rejected_is_wrong_answer"])

    def test_training_inputs_and_checkpoint_order(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertIsNone(find_latest_checkpoint(root))
            for name in ("checkpoint-10", "checkpoint-9", "checkpoint-old"):
                (root / name).mkdir()
            (root / "checkpoint-100").touch()
            self.assertEqual(find_latest_checkpoint(root), str(root / "checkpoint-10"))
            path = root / "train.jsonl"
            path.write_text('{"id": 1}\n\n  \n{"id": 2}')
            self.assertEqual(list(read_jsonl(path)), [{"id": 1}, {"id": 2}])


class TestGeneration(unittest.TestCase):
    def test_prompt_compatibility(self):
        starter = "class Solution:\n    def solve(self):"
        prompt = build_leetcode_prompt(" Test ", starter)
        self.assertEqual(prompt_template_hash(), "678d4ae4")
        self.assertEqual(prompt, build_interface_prompt("Test", "leetcode_pre2024", starter))
        self.assertIn("under 120 words", build_plan_prompt("Test", starter))
        self.assertNotIn("Starter code:", build_leetcode_prompt("Test", " "))
        with patch("src.ollama_client.requests") as requests:
            client = OllamaClient()
            requests.exceptions.Timeout = TimeoutError
            requests.post.return_value.json.return_value = {"response": "```py\nprint(1)\n```"}
            code, _ = client.generate_solution("Test", starter)
            payload = requests.post.call_args.kwargs["json"]
            self.assertEqual(payload["prompt"], format_base_model_pair(prompt, "")[0])
            self.assertNotIn("top_p", payload["options"])
            self.assertEqual(code, "print(1)")

    def test_deepseek_preserves_longest_block(self):
        api = Mock()
        with patch.dict(sys.modules, {"openai": api}):
            from src.deepseek_client import DeepSeekClient

            client = DeepSeekClient(api_key="test", base_url="https://example.com")
            create = client.client.chat.completions.create
            message = SimpleNamespace(content="```python\n   print(1)   \n```\n```python\nprint(222)\n```")
            create.return_value.choices = [SimpleNamespace(message=message)]
            code, _ = client.generate_solution("Test", "def f():")
            self.assertEqual(code, "print(1)")
            self.assertEqual(create.call_args.kwargs["model"], "deepseek-chat")

    def test_batched_generation_metadata(self):
        client = HFClient.__new__(HFClient)
        client.has_adapter = client.plan_mode = client.has_chat_template = client.load_in_4bit = False
        client.eos_token_ids = [9]
        client.model = MagicMock()
        client.tokenizer = Mock(bos_token="", pad_token_id=0)
        client.tokenizer.return_value.to.return_value = {"input_ids": SimpleNamespace(shape=(1, 5))}
        outputs = client.model.generate.return_value
        outputs.__getitem__.return_value.tolist.return_value = [[1, 9], [2, 3]]
        client.tokenizer.decode.side_effect = ["print(1)\n```\nextra", "print(2)"]
        with patch.dict(sys.modules, {"torch": SimpleNamespace(inference_mode=nullcontext)}):
            codes, _, meta = client.generate_samples("Test", "", num_samples=2)
        outputs.__getitem__.assert_called_once_with((slice(None), slice(5, None)))
        self.assertEqual(codes, ["print(1)", "print(2)"])
        self.assertEqual((meta["prompt_tokens"], meta["generated_tokens"], meta["stop_reason"]), (5, 2, "eos"))

    @patch("src.generation.time.sleep")
    def test_retry_policies(self, sleep):
        generate = Mock(side_effect=[TimeoutError(), ValueError(), ("ok", 1.0)])
        self.assertEqual(generate_with_retry(generate, 3, timeout_error=TimeoutError), ("ok", 1.0))
        sleep.assert_called_once_with(2)
        sleep.reset_mock()
        generate = Mock(side_effect=ValueError("failed"))
        with self.assertRaisesRegex(ValueError, "failed"):
            generate_with_retry(generate, 3)
        self.assertEqual([c.args[0] for c in sleep.call_args_list], [1, 2])
        self.assertEqual(generate.call_count, 3)

    def test_last_matching_block_and_unclosed_fence(self):
        text = "```py\ndef f(): return 1\n```\n```python\ndef f(): return 2\n```\n```\nclass Solution: pass\n```"
        self.assertEqual(extract_code(text, "Solution().f"), "def f(): return 2")
        self.assertEqual(extract_code("Plan\n```python\nprint(1)"), "print(1)")


class TestBenchmark(unittest.TestCase):
    def test_legacy_partial_pass(self):
        code = "class Solution:\n    def sub(self, a, b): return a - b"
        cases = [{"input": "b=1, a=3", "expected": 2}, {"input": [1, 2], "expected": 0}]
        result = execute_code(code, cases)
        self.assertEqual((result.passed_tests, result.total_tests), (1, 2))
        self.assertEqual(result.details, ["PASS: Test 1", "FAIL: Test 2"])
        self.assertEqual(result.error_type, "assertion_error")

    def test_official_failures_and_timeout(self):
        test = "def check(f):\n    assert f() == 1\n    assert f() == 2"
        for code, expected in [
            ("def f(): return 1", "assertion_error"),
            ("def f(", "syntax_error"),
            ("while True: pass", "timeout"),
        ]:
            result = execute_code(code, [], test_code=test, entry_point="f", timeout=0.5)
            self.assertEqual(result.total_tests, 2)
            self.assertEqual(result.error_type, expected)

    @patch("src.benchmark.execute_code")
    def test_multisample_preserves_first_pass(self, execute):
        client = Mock()
        client.generate_samples.return_value = (["a", "b", "c"], 2, {"generated_tokens": 9})
        execute.side_effect = [ExecutionResult(passed, 1, int(passed), 1) for passed in (False, True, True)]
        row = benchmark_single(client, Problem({}), "model", backend="hf", num_samples=3)
        self.assertEqual((row.generated_code, row.samples_passed, row.execution_time), ("b", 2, 3))
        self.assertAlmostEqual(compute_stats([vars(row)])["model"].pass_at_k[1], 200 / 3)

    @patch("src.benchmark.ensure_models_available")
    @patch("src.benchmark.OllamaClient")
    def test_each_checkpoint_is_readable(self, _client, _ensure):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            problems = [Problem({"task_id": str(i)}) for i in range(6)]
            rows = []

            def evaluate(problem, model_label, **kwargs):
                if rows:
                    data = json.loads(next(root.glob("*.json")).read_text())
                    self.assertEqual(data["total_results"], len(rows))
                    self.assertEqual(data["results"], rows)
                row = BenchmarkResult(
                    problem.id, "π", "Easy", model_label, True, 1, 1, 1, 0.1,
                    generated_code='print("π")\n', samples_passed=1,
                )
                rows.append(vars(row))
                return row

            with patch("src.benchmark.load_benchmark_split", return_value=problems), \
                    patch("src.benchmark.benchmark_single", side_effect=evaluate):
                results, path = run_benchmark(models=["a", "b"], output_dir=root)
            self.assertEqual(len(results), 12)
            data = json.loads(path.read_text())
            self.assertEqual(data["total_results"], 12)
            self.assertEqual(data["results"], rows)
            self.assertIn("Paired Model Comparison", generate_report(path))
