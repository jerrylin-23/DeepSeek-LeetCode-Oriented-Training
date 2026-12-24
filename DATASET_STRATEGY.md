# Dataset Strategy for Qwen2.5-Coder-14B

## Objective

Improve Python competitive-programming `pass@1` while retaining practical,
general-purpose programming ability, without training on the fixed LeetCode
benchmark in `results/problem_set.json`.

## Recommended Sources

| Source | Use | Reason |
| --- | --- | --- |
| `bigcode/self-oss-instruct-sc2-exec-filter-50k` | General programming primary | Execution-filtered Python tasks covering implementation, debugging, tests, and practical libraries |
| `BAAI/TACO`, train split | Algorithmic primary | Competitive-programming problems with accepted solutions and difficulty metadata |
| `codeparrot/apps`, train split | Secondary ablation | Additional programming problems with Python solutions and test cases |
| `LongQ/leetcode_python` | Do not use in the primary run | High overlap risk with the LeetCode benchmark |
| TACO/APPS test splits | Do not train on them | Preserve published evaluation splits |

Start with a 60/40 general-programming-to-algorithmic mixture:

- 18,000 execution-filtered OSS-Instruct examples
- 12,000 filtered TACO examples

This is large enough to meaningfully specialize the model without making the
first Azure experiment unnecessarily expensive. Compare it against TACO-only
to measure whether benchmark gains require sacrificing general ability.

## Contamination Controls

The preparation script rejects:

1. Every TACO row whose source or URL mentions LeetCode.
2. Exact Question Gauntlet and BigCodeBench-Hard problem identifiers.
3. Exact normalized problem-statement hashes.
4. Problems whose statement token shingles are too similar to either benchmark.
5. Duplicate training statements.
6. Rows without a usable Python solution.

Keep `results/problem_set.json` frozen before preparing data. Never inspect
benchmark failures and then add their solutions to training.

## Experiments

| Run | Dataset | Purpose |
| --- | --- | --- |
| Baseline | No training | Establish Qwen2.5-Coder-14B-Instruct pass@1 |
| A | OSS-Instruct 18K + TACO 12K | Primary balanced result |
| B | TACO 30K, filtered | Measure maximum benchmark specialization |
| C | OSS-Instruct 30K | Measure general-programming specialization |
| D | Best mixture + APPS | Test whether added algorithmic diversity helps |
| E | Best dataset, second epoch | Test whether more training helps or overfits |

Use the same prompt, quantization, generation settings, executor, and hardware
for every base-versus-fine-tuned benchmark comparison.

## Initial Training Configuration

```yaml
model: Qwen/Qwen2.5-Coder-14B-Instruct
method: QLoRA SFT
quantization: 4-bit NF4
compute_dtype: bfloat16
lora_rank: 64
lora_alpha: 128
lora_dropout: 0.05
max_sequence_length: 4096
learning_rate: 0.0001
epochs: 1
effective_batch_size: 32
```

Select the checkpoint using validation loss and a separate development
execution set. Do not select checkpoints using the final 100-problem benchmark.

Evaluate general programming separately using a held-out practical task suite.
The final claim should report both the LeetCode-oriented benchmark and general
programming results, rather than assuming one score represents both abilities.
Use BigCodeBench-Hard Instruct as the primary practical-programming benchmark;
see `GENERAL_PROGRAMMING_EVAL.md` for the comparison design and success
criteria.
