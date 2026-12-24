# General Programming Evaluation

## Core Question

Does balanced fine-tuning improve algorithmic problem solving without reducing
the model's ability to complete practical Python programming tasks?

## Primary Benchmark

Use **BigCodeBench-Hard Instruct** as the primary general-programming benchmark.

- 148 practical Python tasks
- Natural-language instructions rather than algorithm-problem templates
- Diverse standard-library and third-party-library usage
- Executable tests
- Designed to measure complex instructions and function calls

Run the official BigCodeBench evaluator with greedy decoding, batch size one,
and the same inference configuration for every model.

```bash
bigcodebench.evaluate \
  --model MODEL_OR_ADAPTER \
  --execution local \
  --split instruct \
  --subset hard \
  --backend hf \
  --bs 1
```

## Models to Compare

| Model | Purpose |
| --- | --- |
| Base Qwen2.5-Coder-14B-Instruct | Establish general and algorithmic baselines |
| Balanced OSS-Instruct + TACO adapter | Primary model |
| TACO-only adapter | Measure whether algorithm specialization harms general ability |
| OSS-Instruct-only adapter | Measure the value of general-programming specialization |

## Metrics

Report these metrics separately. Do not combine them into one opaque score.

| Capability | Benchmark | Primary Metric |
| --- | --- | --- |
| General practical programming | BigCodeBench-Hard Instruct | `pass@1` |
| Algorithmic programming | Frozen Question Gauntlet set | `pass@1` |
| Reliability | Both | syntax-error, runtime-error, and timeout rates |
| Efficiency | Both | median generated tokens and generation latency |

## Success Criteria

The balanced model succeeds if:

1. Question Gauntlet `pass@1` improves meaningfully over the base model.
2. BigCodeBench-Hard `pass@1` stays within 2 percentage points of the base
   model or improves.
3. It outperforms the TACO-only model on BigCodeBench-Hard.
4. Improvements are not caused by increased syntax errors, runtime errors, or
   timeouts elsewhere.

## Contamination Controls

Before training, freeze the BigCodeBench-Hard task IDs and prompts alongside
the Question Gauntlet benchmark. Reject training examples with:

1. Exact normalized prompt matches.
2. Exact task identifiers or URLs.
3. High token-shingle similarity to either benchmark.

Do not tune mixture ratios or checkpoints directly against the final
BigCodeBench-Hard score. Use validation loss and a separate development set,
then run BigCodeBench-Hard once configurations are frozen.

## Optional Secondary Evaluations

- **DS-1000:** useful if claiming data-science-library programming ability.
- **SWE-bench:** useful later for evaluating an agent that can inspect and edit
  repositories. It is not a clean evaluation of this model-only fine-tuning
  experiment.
