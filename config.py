"""Configuration for LeetCode Benchmark Tool."""

import os

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")


MODELS = {
    "base":     "deepseek-coder:6.7b-base",
    "instruct": "deepseek-coder:6.7b-instruct",
    "tuned":    "deepseek-leetcode",
    "epoch3":   "deepseek-leetcode-epoch3",
    "p3":       "deepseek-leetcode-p3",
}


NUM_PROBLEMS = 100

# Difficulty distribution (problems per difficulty)
DIFFICULTY_DISTRIBUTION = {
    "Easy":   33,
    "Medium": 34,
    "Hard":   33,
}

# Set TOPICS to None to use difficulty-based selection instead.
TOPICS = [
    "Array",
    "String",
    "Hash Table",
    "Dynamic Programming",
    "Binary Search",
    "Tree",
    "Two Pointers",
    "Stack",
    "Greedy",
    "Math",
]

PROBLEMS_PER_TOPIC = 10


EXECUTION_TIMEOUT  = 30   # seconds for code execution
GENERATION_TIMEOUT = 300  # seconds for model generation (local is slower)
MAX_RETRIES        = 2
