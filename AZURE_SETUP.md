# Azure ML Setup

## 1. Publish the Training Files

The Azure files must be committed and pushed before cloning the repository on
Azure. Review the pending changes first:

```bash
cd /Users/jerry/Projects/Question_Gauntlet
git status --short
git diff --check
git add \
  .gitignore \
  AZURE_RUNBOOK.md \
  AZURE_SETUP.md \
  DATASET_STRATEGY.md \
  GENERAL_PROGRAMMING_EVAL.md \
  azure/prepare_training_data.py \
  azure/requirements-azure.txt \
  notebooks/train_qwen25_coder_14b_azure.ipynb
git diff --cached
git commit -m "Add Azure QLoRA training pipeline"
git push origin main
```

Do not add generated datasets, model weights, adapters, or Azure outputs to
Git.

## 2. Create an Azure Machine Learning Workspace

1. Open the Azure portal.
2. Search for **Azure Machine Learning**.
3. Create a workspace in a region with available NVIDIA GPU quota.
4. Open the workspace in Azure Machine Learning Studio.

If a workspace already exists, reuse it.

## 3. Check GPU Quota

In Azure ML Studio:

1. Open **Manage > Compute > Compute instance**.
2. Select **New**.
3. Select **GPU** as the virtual machine type.
4. Prefer a single-GPU A100 instance with at least 40 GB VRAM.

`Standard_NC24ads_A100_v4` is a strong option when available. If Azure reports
insufficient quota, request quota for the relevant GPU VM family or use a
region where the SKU is available.

Enable idle shutdown for 30 minutes. Stop the instance immediately after
training and artifact download.

## 4. Clone the Repository

After the compute instance starts:

1. Open **Applications > Terminal**, or open a terminal from JupyterLab.
2. Run:

```bash
cd ~/cloudfiles/code/Users/$USER
git clone https://github.com/jerrylin-23/DeepSeek-LeetCode-Oriented-Training.git
cd DeepSeek-LeetCode-Oriented-Training
git status
```

Confirm these files exist:

```bash
ls AZURE_RUNBOOK.md
ls azure/prepare_training_data.py
ls notebooks/train_qwen25_coder_14b_azure.ipynb
ls results/problem_set.json
```

## 5. Open the Notebook

From Azure ML Studio:

1. Open **Notebooks**.
2. Navigate to the cloned repository.
3. Open `notebooks/train_qwen25_coder_14b_azure.ipynb`.
4. Attach the notebook to the GPU compute instance.
5. Select a Python 3 kernel.

The Qwen model and datasets are public, so `HF_TOKEN` is optional. If Hugging
Face rate limits downloads, create a read-only Hugging Face token and set it
only in the terminal session:

```bash
export HF_TOKEN="your-read-only-token"
```

Never save the token in the notebook or Git.

## 6. Run the Smoke Test

The notebook defaults to `SMOKE_RUN=1`. Restart the kernel, then run every cell
from top to bottom.

The first run downloads:

- Qwen2.5-Coder-14B-Instruct
- OSS-Instruct
- TACO
- Question Gauntlet source problems
- BigCodeBench-Hard

The downloads and initial preprocessing can take longer than the short smoke
training itself.

Confirm the data manifest reports:

```text
protected_benchmarks.question_gauntlet = 100
protected_benchmarks.bigcodebench_hard = 148
accepted_by_source.oss_instruct > 0
accepted_by_source.taco > 0
```

Also confirm:

- Training and validation losses are finite.
- No CUDA out-of-memory error occurs.
- `adapter-final` is created under the printed output directory.

## 7. Verify the Saved Adapter

In a new notebook cell:

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM

base = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=bnb_config,
    device_map="auto",
    torch_dtype=COMPUTE_DTYPE,
)
tuned = PeftModel.from_pretrained(base, OUTPUT_DIR / "adapter-final")
print("Adapter loaded successfully")
```

Generate five small Python solutions manually. Check for empty, repeated, or
malformed output.

## 8. Run the Full Training

After the smoke run passes:

1. Open a terminal attached to the same compute instance.
2. Set:

```bash
export SMOKE_RUN=0
```

3. Restart the notebook kernel.
4. Run every notebook cell from top to bottom.
5. Confirm the notebook prints `Smoke run: False`.

The full run prepares 18,000 OSS-Instruct examples and 12,000 TACO examples,
then trains for one epoch.

## 9. Preserve the Artifacts

Before stopping the compute instance, download or copy:

- `adapter-final/`
- `manifest.json`
- Trainer state and loss logs
- The exact notebook used for the run

Record:

- Azure GPU SKU
- Base-model identifier and revision
- Package versions
- Training duration
- Peak GPU memory
- Final training and validation loss

## 10. Stop Azure Compute

After confirming artifacts were preserved:

1. Return to **Manage > Compute**.
2. Select the compute instance.
3. Select **Stop**.

Stopped compute avoids GPU runtime charges, but storage charges may remain.
