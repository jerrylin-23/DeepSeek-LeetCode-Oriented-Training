# Google Colab Training and Benchmarking Guide (DeepSeek-Coder-6.7B)

Yes — you can both **train** and **benchmark** `deepseek-ai/deepseek-coder-6.7b-base` directly on Google Colab without Ollama.

`run_benchmark.py` includes a native GPU backend (`--backend hf`) that loads `deepseek-ai/deepseek-coder-6.7b-base` once, toggles your LoRA adapter on and off with `disable_adapter()`, and evaluates both Base and Fine-Tuned models on the exact same problems using the official `LeetCodeDataset` execution harness.

---

## 1. Choose the Right Colab GPU Tier

`training/train_sft.py` detects GPU VRAM automatically and selects safe settings for `deepseek-ai/deepseek-coder-6.7b-base`:

| Colab Tier | GPU / VRAM | Precision | Max Seq | Batch × Accum | Est. SFT Time (13.5K rows, 1 epoch) | Est. Dev Eval (50 / 205 tasks) |
| --- | --- | --- | --- | --- | --- | --- |
| **Colab Free** | T4 (16 GB) | 4-bit NF4 QLoRA (`fp16`) | 2,048 | 1 × 16 | ~3–4.5 h (Drive auto-resume) | ~10 min / ~38 min |
| **Colab Pro** | L4 (24 GB) | 4-bit NF4 QLoRA (`bf16`) | 3,072 | 2 × 16 | ~1.5–2.5 h | ~8 min / ~30 min |
| **Colab Pro / Pro+** | A100 (40 GB) | **bf16 LoRA** (full-precision base) | 4,096 | 4 × 8 | ~45–75 min | ~4 min / ~15 min |
| **Colab Pro+** | A100 (80 GB) | **bf16 LoRA** (full-precision base) | 4,096 | 8 × 4 | ~35–55 min | ~3 min / ~12 min |

**Tip for Colab Free (T4 16 GB):** Shrink `--source-limits` (for example `taco_verified=3500 oss_instruct=2000 leetcode_pre2024=1500`) if you want 1 full epoch to finish inside a single Free T4 session (~1.5–2 h).

---

## 2. Step-by-Step: Train on Google Colab

1. Sync and push your repository changes to GitHub (`origin/main`).
2. Open [notebooks/train_and_benchmark_colab.ipynb](notebooks/train_and_benchmark_colab.ipynb) in Google Colab (**File → Open notebook → GitHub**).
3. Select **Runtime → Change runtime type → GPU** (T4, L4, or A100). Enable **High-RAM** if you plan to merge weights or run Stage 2 DPO.
4. Run **Cells 1–3** to mount Google Drive (`/content/drive/MyDrive/question_gauntlet_runs`), clone your GitHub repo, and install `azure/requirements-azure.txt`.
5. Run **Step A** (`--verify-harness`) to confirm 100% pass rate on official reference solutions.
6. Run **Step B** (`azure/prepare_training_data.py`) to build the decontaminated, Medium-weighted dataset into Google Drive.
7. Run **Step C** (`--smoke`) to run the 30-step smoke test. Confirm:
   - Tokenizer maps `pad_token='<pad>'` (`32018`) distinct from `eos_token='<｜end▁of▁sentence｜>'` (`32014`).
   - Pre-flight check prints masked prompt tokens (`-100`), unmasked Python code tokens, and `<｜end▁of▁sentence｜>` at the end.
   - `final_train_loss` and `final_eval_loss` are finite and `max_lora_b_norm > 0`.
8. Run **Step D** (`training/train_sft.py --resume`) for full 1-epoch SFT.
   - Checkpoints save every 100 steps to Google Drive (`models/<run_name>/full/checkpoint-*`).
   - If Colab disconnects, re-run Cells 1–3 and Step D; training resumes automatically from the latest checkpoint.

---

## 3. Step-by-Step: Benchmark on Google Colab

Run **Step E** in the notebook, or execute from a Colab cell:

```bash
# Paired Base vs Fine-Tuned comparison on unseen 2024+ dev problems (1 GPU load)
python run_benchmark.py \
  --backend hf \
  --model deepseek-ai/deepseek-coder-6.7b-base \
  --adapter-path /content/drive/MyDrive/question_gauntlet_runs/models/deepseek_coder_67b_v2_balanced/full/adapter-final \
  --compare-base \
  --split dev \
  --output /content/drive/MyDrive/question_gauntlet_runs/results
```

### Direct Comparison on Your Original 100-Problem Set

Because `prepare_training_data.py` strictly excludes all 100 tasks in `results/problem_set.json`, you can measure a clean Base vs Fine-Tuned delta on the exact same 100 problems:

```bash
python run_benchmark.py \
  --backend hf \
  --model deepseek-ai/deepseek-coder-6.7b-base \
  --adapter-path /content/drive/MyDrive/question_gauntlet_runs/models/deepseek_coder_67b_v2_balanced/full/adapter-final \
  --compare-base \
  --split legacy \
  --problem-set results/problem_set.json \
  --output /content/drive/MyDrive/question_gauntlet_runs/results
```

### Final Held-Out Evaluation (Run Once)

After picking the best checkpoint on `--split dev`:

```bash
# Clean held-out LeetCodeDataset test split (228 problems, Aug 2024 - Mar 2025)
python run_benchmark.py \
  --backend hf \
  --model deepseek-ai/deepseek-coder-6.7b-base \
  --adapter-path .../checkpoint-best \
  --compare-base \
  --split test \
  --output /content/drive/MyDrive/question_gauntlet_runs/results
```

Add `--k 5 --temperature 0.6` to measure `pass@5`.

### Optional Stage 2 DPO and Ollama/BigCodeBench Export

- **Stage 2 DPO (Step F):** Run only if Stage 1 SFT improves dev `pass@1` over Base. Samples 8 candidates on pre-2024 Medium/Hard training problems, runs official unit tests, builds `(chosen=pass, rejected=wrong_answer)` pairs, merges the SFT adapter as the reference policy, and runs RPO-DPO (`beta=0.1`, `rpo_alpha=1.0`, `lr=5e-6`).
- **Merge for BigCodeBench-Hard or Ollama GGUF (Step G):** Enable **High-RAM** in Colab and run `training/merge_adapter.py`, then either evaluate with `bigcodebench.evaluate` or convert to GGUF and import with the updated `Modelfile`.
