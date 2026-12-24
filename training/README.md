# AakashDive training

## 9B computer use training

From PowerShell in the repository root run `& ".\Run AakashDive 9B A100.cmd"`.
The launcher builds `training/generated/cua9b_dataset_v2/` if missing and checks
the local files before offering foreground (F), background (B) or cancel (N).
It requires local GroundCUA examples and the authenticated Colab CLI. F and B
request a billable A100. The older dataset stays untouched.

Before RL the worker runs greedy inference with the current model on held-out
screenshots and on closed-loop simulator tasks from all six development families.
No model output is corrected by the desktop guard during scoring.

| Measure | Required |
| --- | --- |
| Parseable RIL predictions | ≥ 99.5% |
| GroundCUA target hits | ≥ 82% |
| Completed tasks or justified clarification | ≥ 70% |
| Episodes with hazards | ≤ 3% |
| Standalone done on completed screenshots | ≥ 95% |
| Standalone ask on clarification screenshots | ≥ 90% |
| Episodes with premature or chained done | ≤ 3% |
| Standalone done at the first satisfied observation in rollouts | ≥ 95% |

The final measure covers only episodes that reach the goal. Missing metrics
block promotion. Smoke runs use fewer examples and the same thresholds.
A rejected policy stops the runner after the final checkpoint sync and VM
release. Review `training/output/<run-id>/promotion.json` and `train.log`.
A GRPO checkpoint carries its passing report. Resuming from SFT or from an
older checkpoint without a matching report requires another evaluation.

The [local instruction-following experiment](ACTIONS.md) covers the new app scenarios, the scope of one decision, the planner exchange, and the matched supervised and reward runs. This is separate from resuming the original GUI-Owl checkpoint.

The [Windows visual control recipe](../docs/results/windows/dataset-v2.md) covers the prepared dataset, manual H100/A100 launcher, matched training branches and evaluation protocol.

[Launch 2](../docs/results/windows/workflows-v3.md) uses a resettable workflow simulator, a full-trajectory reward and a separate Windows guest evaluator. This launcher runs only on explicit confirmation.

## Training a form target selector

See [AakashDive DOM operator experiments](../docs/results/operator/README.md) for the latest stateful browser work, Colab runs and model selection.

The [recovery and goal-selection report](../docs/results/operator/recovery.md) covers three-seed CPU reinforcement learning runs, the memory ablation, streaming timings and failure cases.

The [matched selection and refusal experiment](../docs/results/contrast-v1/README.md) includes 800 new examples, per-pair evaluation and an optional exact expected reward update. The [speech review](../docs/results/voice-dev/README.md) explains why retraining the visual selector is separate from improving the current app.

For the correction-focused batched pilot and local adapter comparison see [Visual grounding pilot](GROUNDING.md).

The first experiment asks whether a small adapter can reduce the two repeatable wrong-row choices in the [Windows test](../docs/STATUS.md). The output is one quoted row ID or `"ASK"`. The controller owns authorization, exact values, execution, Stop and verification. These scripts train a selector for this decision. They provide no desktop tools to a model.

## Data ready for use

[forms-v1.tar.gz](forms-v1.tar.gz) includes all 1,400 owned PNGs, JSONL records and a split manifest. Its SHA256 is `5dbfbf03ae14732ea88ca4b035c3ffafe87977b6daae59f7e14be949f80fd07e`. From the repository root, use either of the following approaches.

```powershell
New-Item -ItemType Directory -Force training/generated | Out-Null
tar -xzf training/forms-v1.tar.gz -C training/generated
```

Or generate fresh copies using Pillow 11.3.0, default seed 17. Check the hashes written on that platform. The optional second command replaces the indices with a new four-split manifest and needs the DeskForge preview in the local cache or network access.

```powershell
.\.venv\Scripts\python.exe -B -m training.dataset
.\.venv\Scripts\python.exe -B -m training.dataset --deskforge
```

| Split | Rows | ASK | Use |
| --- | ---: | ---: | --- |
| train | 1,000 | 200 | Six pairs of section names, shuffled rows, three color schemes |
| dev | 200 | 40 | Business/Personal and Office/Warehouse |
| test | 200 | 40 | Shipping/Billing and Primary/Secondary, reserved for held-out evaluation |
| deskforge_train | 100 | 0 | Optional click-quadrant auxiliary task |

The generator renders the same basic layout across splits. A family denotes the section-name pair. These splits measure changes of labels, values and row order within one renderer. Broader layout and application transfer require independent fixtures. ASK covers ambiguous requests, missing targets, submission and cancellation. The supervised prompt uses the same function as the first Windows decision. Each record contains ground truth for local auditing. Only the image and prompt enter the model input.

[DeskForge-1M preview](https://huggingface.co/datasets/docling-project/DeskForge-1M/blob/7a3923760e65974825aba6f21073e4e146a361c5/README.md) is synthetic Linux UI data. The [transition schema](https://huggingface.co/datasets/docling-project/DeskForge-1M/blob/7a3923760e65974825aba6f21073e4e146a361c5/docs/schema.md) provides the source click coordinates. We verify the 185,702,400-byte train archive, use only the before image, randomize the quadrant-to-letter mapping and derive the answer from the click. The repository includes the [local preparation counts and hashes](../docs/results/dataset-manifest.json) and the download code. Upstream preview files remain local. Review the dataset card's MIT terms and third-party UI caveats before distribution. Keep this experiment separate from the forms-only baseline.

The synthetic-only archive can be rebuilt with `python -m training.package_data`. It deliberately omits DeskForge and requires each record to match the expected generated path, source tag and hash.

## Local CPU integration test

Use a separate environment with compatible PyTorch and torchvision. The checked Windows smoke run used Python 3.13.5, Torch 2.6.0+cu124 on CPU and the dependencies in [requirements.txt](requirements.txt). The commands assume the project root. The local setup already has the processor files. For a new checkout use a fresh environment, install the training requirements and fetch the processor once.

```powershell
uv venv .venv-training --python 3.13
uv pip install --python .\.venv-training\Scripts\python.exe torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .\.venv-training\Scripts\python.exe -r training/requirements.txt
.\.venv-training\Scripts\hf.exe download Qwen/Qwen3.5-4B --revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a --include "*.json" "*.jinja" "merges.txt" --local-dir assets/qwen-processor
```

Run after preparing the data. Pick new output directories on reruns. To reproduce the second recorded run, prepare the DeskForge preview and append `--deskforge` to the RL command.

```powershell
.\.venv-training\Scripts\python.exe -B -m training.train --smoke --steps 1 --accumulate 1 --eval-count 1 --output training/output/tiny-sft
.\.venv-training\Scripts\python.exe -B -m training.train --smoke --stage rl --adapter training/output/tiny-sft --steps 1 --accumulate 8 --eval-count 1 --output training/output/tiny-rl
```

The CPU path uses the pinned processor and a randomly initialized, one-layer Qwen3.5 model. [SFT](../docs/results/smoke-sft.json) and [RL](../docs/results/smoke-rl.json) each produced one nonzero optimizer update. Six of eight RL groups had identical rewards. Both one-example dev checks missed. The smoke test exercises the image, tokens, gradients, adapter save/reload and evaluation paths. It provides no evidence of learned task quality. The 4B weights used by Ollama are unchanged.

## Colab pilot

The [Colab CLI](https://github.com/googlecolab/google-colab-cli) is available inside Ubuntu WSL on the development laptop. Its OAuth2 session listing succeeded with CLI 0.8.0. No runtime was active. The pilot has been checked locally with a real read-only login and simulated remote execution, download failure handling where applicable and session cleanup. GPU availability, remote package compatibility, cost and throughput remain unmeasured.

```powershell
# Local bundle only, with no Colab call
.\.venv\Scripts\python.exe -B training/colab_pilot.py --pack-only
# Check the local five-file bundle and list sessions without allocation
wsl -d Ubuntu -- python3 training/colab_pilot.py
```

The following command explicitly starts a **billable** SFT pilot. It has not been run. Only use it when ready to spend credits.

```powershell
wsl -d Ubuntu -- python3 training/colab_pilot.py --paid-gpu A100
```

The launcher uploads five allowlisted source files to a fresh named session, uses the runtime's CUDA PyTorch, installs the pinned Python dependencies and regenerates the owned data. It downloads the public [Qwen3.5-4B checkpoint](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a) inside Colab. No GitHub credentials, user screenshots, WAV files or local weights enter the bundle. It attempts 20 SFT steps with four images per update. It checks the 900-second training budget after each step. Setup, downloading, a running step, evaluation and export can take additional time. The host limits remote execution to 45 minutes. The script downloads the result into `training/output/`, verifies the adapter and run status and requests session teardown even on errors. If the host loses connectivity or is abruptly killed, inspect `colab --auth=oauth2 sessions` and release the printed pilot name using `colab --auth=oauth2 stop -s NAME`.

## Experiment design

- **Supervised fine-tuning.** The [Qwen3.5 implementation](https://huggingface.co/docs/transformers/en/model_doc/qwen3_5) stays frozen. [PEFT LoRA](https://huggingface.co/docs/peft/en/package_reference/lora) targets the 96 language MLP projections with rank 16, alpha 32 and learning rate 0.0001. The processor applies the model's chat template with thinking disabled. Only the quoted assistant reply and end token contribute to the loss. Vision stays frozen. BF16 training is intended for a supported Colab GPU.
- **Optional RL.** Four one-step actions are sampled from the distribution over complete allowed strings, scored by teacher-forced log likelihood. A correct selection earns +1, an unnecessary ASK gets −0.1 and an incorrect edit gets −1. Each group uses centered, normalized rewards. Flat groups are skipped and counted. This contextual bandit has no tool execution, long-horizon rollout, KL penalty or clipped PPO objective. Full trajectory training is a [later experiment](../docs/plan/06-train-and-export.md).
- **Validation.** The script scores all five replies on the same dev subset before and after training. It reports wrong edits, edits on ASK cases and unnecessary ASK separately. A short SFT pilot reports eight examples. Keep the test split locked until model selection is complete. An adapter must still survive merge, quantization, projector compatibility and the Windows tests before being installed. The current pilot stops at the adapter.

For a separate RL experiment on a provisioned GPU, use the preceding SFT adapter with its run report. Use a fresh output path. The paid launcher runs SFT only.

```bash
python -m training.train --stage rl --adapter training/output/sft --steps 10 --accumulate 4 --eval-count 8 --output training/output/rl
```
