# Agent Benchmark Plan

This project should use two benchmark tracks:

1. **Full local/open-model gauntlet**
2. **Smaller subscription-agent gauntlet**

The goal is to compare raw code models, cloud/API models, and full coding agents without mixing them into one misleading score.

## Benchmark Tracks

| Track | Systems | Suggested N | Notes |
| --- | --- | ---: | --- |
| Local/open models | Ollama, Kaggle, Colab, Hugging Face models | 100 | Main benchmark. Cheap enough to run repeatedly. |
| API models | Gemini API free tier, OpenRouter free models, paid APIs if used | 20-100 | Depends on quota and cost. Use the same executor. |
| Subscription agents | Claude Code, Codex, Antigravity | 20-30 | Usage-limited. Label as agentic results, not raw model results. |

## Why Agents Need A Smaller Gauntlet

Claude Code, Codex, and Antigravity are not simple model endpoints. They may inspect files, reason for longer, run commands, retry, summarize context, and use tools. A 100-question gauntlet can consume subscription limits quickly, especially if pass@5 or pass@10 is used.

Use subscription agents for impressive comparison rows, not for high-volume evaluation.

## Recommended Evaluation Sizes

| Stage | Questions | Purpose |
| --- | ---: | --- |
| Smoke test | 5 | Verify prompt format, output capture, and executor compatibility. |
| Small agent eval | 20 | Good first comparison for Claude Code, Codex, and Antigravity. |
| Medium agent eval | 30-50 | Use only if subscription quota allows. |
| Full gauntlet | 100 | Reserve for local/open models or cheap API models. |

## Strict Agent Protocol

To conserve usage and keep results comparable, use one-shot generation:

```text
Solve this problem. Output only the complete Python solution code.
Do not run tests. Do not revise. Do not explain.
```

Then save the generated solution and run this project's executor on it. The benchmark harness should be the only source of pass/fail results.

## Reporting

Keep leaderboard categories separate:

| Category | System | N | Metric |
| --- | --- | ---: | --- |
| Local LLM | Qwen2.5-Coder 7B | 100 | pass@1 |
| Local LLM | DeepSeek-Coder 6.7B | 100 | pass@1 |
| Fine-tuned LLM | deepseek-leetcode | 100 | pass@1 |
| API model | Gemini API | 20-100 | pass@1 |
| Agent | Claude Code | 20 | pass@1 |
| Agent | Codex | 20 | pass@1 |
| Agent | Antigravity | 20 | pass@1 |

Do not directly claim that an agent score is a raw model score. The correct framing is:

> Raw local models vs cloud/API models vs full coding agents on the same execution-based coding gauntlet.

## Practical Next Step

Run:

1. 100 questions on local/open models.
2. 20 shared questions on Claude Code, Codex, and Antigravity.
3. One report with separate sections for local models, APIs, and agents.
