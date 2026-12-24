# Roadmap: From "I fine-tuned a model" to "I ran a model evaluation study"

The goal of this roadmap is to shift the project's framing. Right now it reads as a one-off fine-tuning experiment. The endgame is a benchmarking framework plus a comparison study, which is the kind of artifact an ML team actually respects.

Current baseline (3-epoch fine-tune of deepseek-coder:6.7b-base):

| Model | Overall | Easy | Medium | Hard |
|-------|---------|------|--------|------|
| base | 24% | 30.3% | 32.4% | 9.1% |
| fine-tuned | 34% | 52% | 27.8% | 28.6% |

Known issues: medium regressed (-13%), base model is dated, eval is pass@1 only, results are not comparable to any published benchmark, model is not published anywhere.

---

## Phase 0 — Quick wins, near-zero compute (this weekend)

These cost almost nothing and immediately raise credibility.

- [ ] **Publish the model to Hugging Face.** The 160MB LoRA adapter and merged FP16 model are already trained. The MODEL_CARD.md is already written. One hour of work turns a local experiment into a public, verifiable artifact. Add the eval table and a usage snippet.
- [ ] **Add pass@k to the benchmark.** Currently eval is pass@1 (single greedy decode). Add pass@1 / pass@5 / pass@10 by sampling multiple completions per problem at temperature ~0.6 and marking a problem solved if any sample passes. This is the standard reporting format in code-LLM papers and makes the numbers both stronger and comparable.
- [ ] **Add HumanEval + MBPP as eval sets.** Run the same models against these two standard benchmarks alongside your LeetCode eval. The moment you report HumanEval pass@1, a reviewer can place your results next to published numbers. That comparability is what separates a hobby project from a study.

**What this adds to the resume:** "published a fine-tuned model to Hugging Face" and "evaluated on HumanEval/MBPP with pass@k" are phrases that signal you know the field's conventions.

---

## Phase 1 — Fix the science (diagnosis + one retrain)

The medium regression is a feature, not a bug, if you handle it well. Finding a regression, diagnosing it, and fixing it is a stronger story than a flat "+42%."

- [ ] **Diagnose the medium regression.** Check the difficulty distribution in the training data (`data/problems.json` and the LongQ dataset). If easy and hard are over-represented, the model overfit to the extremes. Read 5-10 failed medium transcripts to confirm the failure mode.
- [ ] **Retrain with balanced sampling.** Stratify so each epoch sees a balanced easy/medium/hard mix. Also try 5 epochs and LoRA rank 32 or 64 (up from the likely 16) for more capacity on algorithmic reasoning.
- [ ] **Write the finding up.** "Targeted curation fixed a difficulty-distribution-induced regression" is a sentence that signals scientific rigor.

**What this adds:** Demonstrates you can debug a model, not just run a training script.

---

## Phase 2 — Modernize the base (Azure A100 via GitHub Student)

The 6.7B coder model is dated. DeepSeek-V3, R1, and Qwen2.5-Coder are the current frontier of open code models.

- [ ] **Request Azure GPU quota now.** GitHub Student Pack gives $100 Azure credit. Target VM `Standard_NC24ads_A100_v4` (A100 80GB). Quota approval takes 1-2 business days, so submit before you need it.
- [ ] **Fine-tune a modern base.** Swap to Qwen2.5-Coder-7B and/or DeepSeek-Coder-V2-Lite. Each run is under an hour on an A100, so $100 covers many runs.
- [ ] **Answer the interesting question:** does fine-tuning still help on a much stronger base, or has the base already saturated LeetCode patterns? That single comparison is the genuinely novel finding in this whole project. If FT still helps on a strong base, that's a real result. If it does not, that's also a real result and an honest one.

**What this adds:** Moves you from "trained a small old model" to "studied whether fine-tuning transfers across model generations."

---

## Phase 3 — Reframe as a benchmark framework + leaderboard

This is the highest-leverage phase for both GitHub stars and recruiter attention.

- [ ] **Make the harness model-agnostic.** Accept any model via Ollama, Hugging Face, or API (OpenAI, Anthropic, Google). You already have `ollama_client.py` and `deepseek_client.py`; generalize the interface.
- [ ] **Run a full comparison.** Base models, your fine-tunes, and frontier APIs (GPT-4o, Claude, Gemini) all through the same sandboxed eval on the same problem set.
- [ ] **Publish a leaderboard.** A single table comparing all models on LeetCode + HumanEval + MBPP with pass@1/5/10 and difficulty breakdowns. This is the shareable centerpiece.

**What this adds:** The project becomes "I built an eval framework and ran a model comparison study," which is the actual job of an applied ML engineer.

---

## Phase 4 — Distribution (turn the work into reputation)

Work nobody sees does not move your profile.

- [ ] **Write a technical blog post / README narrative.** Lead with three findings: dataset quality beats size (you already have this), the difficulty-distribution regression and fix, and whether fine-tuning still helps on strong modern bases.
- [ ] **Publish a curated dataset card on Hugging Face** if you build your own balanced/CoT problem set.
- [ ] **Post it.** r/LocalLLaMA and r/MachineLearning value rigorous eval work. A clean leaderboard table is exactly the kind of thing that gets upvotes and stars.

**What this adds:** Stars, a citable writeup, and a link you can put on your resume that survives a recruiter clicking it.

---

## Stretch — Reasoning traces (R1-style)

The dataset is problem + solution only, no reasoning. Adding chain-of-thought traces (either from an existing CoT dataset or generated with a larger model) is the highest-ceiling improvement and rides the current R1 reasoning wave. Save this for after Phase 3 lands.

---

## Suggested order

Phase 0 first (cheap, immediate credibility), then Phase 1 (rigor story), then 2 and 3 in parallel once Azure quota clears, then 4 to harvest the reputation. The single most impressive deliverable is the Phase 3 leaderboard plus the Phase 2 "does FT transfer across generations" finding.
