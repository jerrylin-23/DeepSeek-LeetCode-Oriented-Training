# Azure Training Runbook

## Launch Decision

Start with the smoke run. Do not launch the full 30,000-example run until the
smoke run finishes and its artifacts can be loaded.

The notebook defaults to:

```text
SMOKE_RUN=1
500 prepared examples
0.05 epoch
BigCodeBench-Hard and Question Gauntlet decontamination enabled
```

## Compute

Use a single NVIDIA GPU:

- Start with 24 GB VRAM for the smoke run.
- Prefer 40 GB VRAM for the full run to leave room for 4,096-token sequences.
- If 24 GB runs out of memory, use 40 GB rather than weakening the experiment
  before establishing the baseline configuration.

## Smoke-Run Acceptance Checks

Proceed to the full run only if:

1. The data manifest reports 100 protected Question Gauntlet tasks and 148
   protected BigCodeBench-Hard tasks.
2. Both `oss_instruct` and `taco` appear in `accepted_by_source`.
3. Training and validation loss are finite.
4. At least one checkpoint and `adapter-final` are written.
5. The saved adapter reloads with the original Qwen base model.
6. A five-prompt manual check produces valid Python rather than empty,
   repeated, or corrupted output.

## Full Run

Set this before executing the notebook from the beginning:

```bash
export SMOKE_RUN=0
```

The full run uses:

- 18,000 OSS-Instruct examples
- 12,000 filtered TACO examples
- one epoch
- effective batch size 32
- QLoRA rank 64

Do not change the dataset mixture, learning rate, LoRA rank, prompt format, or
benchmark sets during this first full run. That result becomes the reference
for later ablations.

## After Training

1. Download the adapter and manifest.
2. Load the adapter locally with the same Qwen base-model revision.
3. Benchmark the base and tuned models with identical quantization, prompts,
   generation settings, and hardware.
4. Run Question Gauntlet and BigCodeBench-Hard separately.
5. Record pass@1, syntax errors, runtime errors, timeouts, tokens, and latency.
