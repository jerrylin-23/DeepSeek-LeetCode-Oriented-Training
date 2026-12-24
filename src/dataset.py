"""Dataset loader for LeetCode problems from HuggingFace."""

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Optional

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **kwargs):
        return iterable

import config


class Problem:
    """Represents a LeetCode problem with official and legacy test cases."""

    def __init__(self, data: dict):
        self.id = str(data.get("task_id", data.get("question_id", "unknown")))
        self.question_id = int(data["question_id"]) if str(data.get("question_id", "")).isdigit() else None
        self.title = self.id.replace("-", " ").title()
        self.difficulty = data.get("difficulty", "Medium")
        self.description = data.get("problem_description", "")
        self.starter_code = data.get("starter_code", "")
        self.solution = data.get("completion", "")
        self.prompt = data.get("prompt", "")
        self.test = data.get("test", "")
        self.entry_point = data.get("entry_point", "")
        self.estimated_date = str(data.get("estimated_date") or "")
        self.tags = list(data.get("tags") or [])
        self.test_cases = self._extract_test_cases(data)
        self.raw_data = data

    def _extract_test_cases(self, data: dict) -> list:
        """Extract legacy input_output test cases from the problem data."""
        test_cases = []
        if "input_output" in data and data["input_output"]:
            for item in data["input_output"]:
                if isinstance(item, dict):
                    test_cases.append({
                        "input": item.get("input", ""),
                        "expected": item.get("output", ""),
                    })
        return test_cases

    def has_official_tests(self) -> bool:
        """Return True if official LeetCodeDataset check harness fields exist."""
        return bool(self.test and self.entry_point)

    def __repr__(self):
        return f"Problem({self.id}: {self.title} [{self.difficulty}])"


# ── Dataset Loading ──────────────────────────────────────────────────

def load_leetcode_dataset(
    cache_path: Optional[Path] = None,
    split: str = "train",
) -> list[Problem]:
    """Load LeetCode problems from local cache or HuggingFace (`newfacade/LeetCodeDataset`)."""
    if cache_path is None:
        filename = "problems.json" if split == "train" else f"problems_{split}.json"
        cache_path = Path("data") / filename

    if cache_path.exists():
        print(f"Loading cached problems from {cache_path}")
        with open(cache_path, "r") as f:
            data = json.load(f)
        return [Problem(p) for p in data]

    from datasets import load_dataset

    print(f"Downloading newfacade/LeetCodeDataset ({split}) from HuggingFace...")
    dataset = load_dataset("newfacade/LeetCodeDataset", split=split)

    problems = []
    for item in tqdm(dataset, desc=f"Processing {split} problems"):
        problem_dict = dict(item)
        if problem_dict.get("estimated_date"):
            problem_dict["estimated_date"] = str(problem_dict["estimated_date"])
        problems.append(problem_dict)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "w") as f:
        json.dump(problems, f, indent=2)

    print(f"Cached {len(problems)} problems to {cache_path}")
    return [Problem(p) for p in problems]


def load_benchmark_split(
    split: str = "legacy",
    problem_set_path: Optional[Path] = None,
    data_dir: Path = Path("data"),
    max_problems: Optional[int] = None,
) -> list[Problem]:
    """
    Load a clean, reproducible benchmark split:
      - 'legacy': fixed problem IDs from `problem_set_path` (default: results/problem_set.json)
      - 'dev':    LeetCodeDataset train problems with estimated_date >= 2024-01-01,
                  excluding any legacy problem_set IDs (used for checkpoint selection)
      - 'test':   official LeetCodeDataset test split (Aug 2024 - Mar 2025, 228 problems)
    """
    if split == "test":
        problems = load_leetcode_dataset(cache_path=data_dir / "problems_test.json", split="test")
        problems = [p for p in problems if p.has_official_tests() or p.test_cases]
    elif split == "dev":
        train_problems = load_leetcode_dataset(cache_path=data_dir / "problems.json", split="train")
        excluded: set[str] = set()
        legacy_path = problem_set_path or Path("results/problem_set.json")
        if legacy_path.exists():
            excluded = set(json.loads(legacy_path.read_text()))
        problems = [
            p for p in train_problems
            if p.estimated_date >= "2024-01-01"
            and p.id not in excluded
            and (p.has_official_tests() or p.test_cases)
        ]
        problems.sort(key=lambda p: (p.estimated_date, p.id))
    elif split == "legacy":
        train_problems = load_leetcode_dataset(cache_path=data_dir / "problems.json", split="train")
        pset_path = problem_set_path or Path("results/problem_set.json")
        if not pset_path.exists():
            raise FileNotFoundError(
                f"Frozen problem set not found at {pset_path}. Pass --problem-set explicitly."
            )
        problem_ids = json.loads(pset_path.read_text())
        by_id = {p.id: p for p in train_problems}
        problems = [by_id[pid] for pid in problem_ids if pid in by_id]
        missing = len(problem_ids) - len(problems)
        if missing:
            raise ValueError(f"{missing} problem IDs from {pset_path} were not found in dataset.")
    else:
        raise ValueError(f"Unsupported split '{split}'. Choose from: legacy, dev, test.")

    if max_problems is not None and max_problems > 0:
        problems = problems[:max_problems]
    return problems


# ── Problem Selection ────────────────────────────────────────────────

def select_problems(
    problems: list[Problem],
    num_problems: int = config.NUM_PROBLEMS,
    distribution: dict = config.DIFFICULTY_DISTRIBUTION,
    topics: list = None,
    problems_per_topic: int = None,
    seed: int = 42,
) -> list[Problem]:
    """Select problems by topic (if configured) or by difficulty."""
    random.seed(seed)

    if topics is None:
        topics = getattr(config, "TOPICS", None)

    if problems_per_topic is None:
        problems_per_topic = getattr(config, "PROBLEMS_PER_TOPIC", 10)

    valid_problems = [p for p in problems if p.has_official_tests() or p.test_cases]

    if topics:
        return _select_by_topic(valid_problems, topics, problems_per_topic, num_problems)
    return _select_by_difficulty(valid_problems, distribution, num_problems)


def _select_by_topic(
    problems: list[Problem],
    topics: list[str],
    per_topic: int,
    max_problems: int,
) -> list[Problem]:
    """Select problems evenly distributed across topics."""
    by_topic = defaultdict(list)

    for p in problems:
        for tag in p.tags:
            if tag in topics:
                by_topic[tag].append(p)

    selected = []
    seen_ids = set()

    for topic in topics:
        available = [p for p in by_topic[topic] if p.id not in seen_ids]
        if len(available) < per_topic:
            print(f"Warning: Only {len(available)} {topic} problems available")
            sample = available
        else:
            sample = random.sample(available, per_topic)

        for p in sample:
            seen_ids.add(p.id)
            selected.append(p)

    print(f"Selected {len(selected)} problems across {len(topics)} topics")
    random.shuffle(selected)
    return selected[:max_problems]


def _select_by_difficulty(
    problems: list[Problem],
    distribution: dict,
    max_problems: int,
) -> list[Problem]:
    """Select problems by difficulty distribution."""
    by_difficulty = {"Easy": [], "Medium": [], "Hard": []}

    for p in problems:
        if p.difficulty in by_difficulty:
            by_difficulty[p.difficulty].append(p)

    selected = []
    for difficulty, count in distribution.items():
        available = by_difficulty.get(difficulty, [])
        if len(available) < count:
            print(f"Warning: Only {len(available)} {difficulty} problems available")
            selected.extend(available)
        else:
            selected.extend(random.sample(available, count))

    random.shuffle(selected)
    return selected[:max_problems]


if __name__ == "__main__":
    problems = load_leetcode_dataset()
    print(f"Loaded {len(problems)} problems")
    selected = select_problems(problems, num_problems=10)
    for p in selected:
        print(f"  - {p} (official_tests={p.has_official_tests()})")
