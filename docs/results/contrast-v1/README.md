# Five-choice selector experiment

The [first adapter](../grounding-01/README.md) corrected two repeatedly seen layouts. On [fresh development forms](../grounding-02/README.md), both variants guessed on all four duplicates. The original generator included ambiguous wording and unrelated requests but never made the requested label appear twice. The app already has structured fields and uses a uniqueness check. This experiment is for future screenshot-only selection.

## Matched examples

[Generator](../../../training/contrast.py) · [Manifest](manifest.json)

The seed-17 dataset has 320 training pairs and 80 development pairs. Each includes a positive example with exactly one matching row and a negative example requiring ASK. On duplicates and missing fields, only the labels change. For ambiguous and denied commands, the same image is intentional. Negative examples cycle through duplicate, missing, duplicate, missing, ambiguous and denied. Some positives also contain repeated distractors or alternate labels. Both arms use shuffled rows, banners and list or card layouts. Section families and image hashes are disjoint across splits. The original 200-case test set remains reserved. Development still shares rendering code and value vocabulary with training.

The trainer reports per-group accuracy, complete pairs, pairs with both decisions correct, wrong edits and unnecessary ASK. Always asking earns 50% row accuracy and zero complete successes. The metric is selection by likelihood of the five complete replies. Verify actual generation independently after export.

## Local checks

The smoke model has one randomly initialized language layer. The two reward stages start separately from the same [one-update SFT checkpoint report](sft.json). The smoke run uses eight training examples, four samples per group for sampled RL and two development examples. Neither method got both decisions right.

| Update | Zero-signal groups | Gradient norm | Correct after |
| --- | ---: | ---: | ---: |
| [Sampled RL](rl.json) | 7/8 | 0.01825 | 1/2 |
| [Exact expected reward](exact.json) | 0/8 | 0.01518 | 1/2 |

Both assign +1 to a correct reply, −0.1 to an unnecessary ASK and −1 to a wrong row. Sampled RL centers and scales observed rewards. Exact mode normalizes the five sequence likelihoods and differentiates the mean reward, recomputing one reply at a time to limit activation memory. Its weight for reply i is p(i) × (reward(i) − mean reward). It trades extra backward passes for removal of sampling noise. The gradient check compares it with direct automatic differentiation for every possible target. These tests establish code and data compatibility only.

## Reproduction

Use the environments and cached processor in the [training guide](../../../training/README.md). Choose new output folders for reruns. The default dataset directory already exists on the development laptop.

~~~powershell
.\.venv\Scripts\python.exe -B -m training.contrast
.\.venv-training\Scripts\python.exe -B -m training.verify_exact
.\.venv-training\Scripts\python.exe -B -m training.train --smoke --data training/generated/contrast-v1 --steps 1 --accumulate 2 --eval-count 2 --output training/output/contrast-smoke
foreach ($stage in 'rl','exact') {
    .\.venv-training\Scripts\python.exe -B -m training.train --smoke --data training/generated/contrast-v1 --adapter training/output/contrast-smoke --stage $stage --steps 1 --accumulate 8 --eval-count 2 --output "training/output/contrast-smoke-$stage"
}
~~~

## Optional full pilot

Run only on a separately provisioned BF16 CUDA host with the repository and training dependencies. These commands have **not** been run. The existing Colab launcher targets the older data. The local RTX 2060 is unsuitable for this recipe. Training checks a 900-second budget between steps. Evaluation scores five answers per image before and after training, outside the step budget. Inspect status and compare only matched completed steps.

~~~powershell
python -m training.contrast
python -m training.train --data training/generated/contrast-v1 --steps 160 --accumulate 4 --eval-count 160 --output training/output/contrast-sft
python -m training.train --data training/generated/contrast-v1 --stage exact --adapter training/output/contrast-sft --steps 10 --accumulate 4 --eval-count 160 --output training/output/contrast-exact
~~~

Start with SFT. Only try reward updates for persistent decision failures. Keep the verifier and run a fresh paired Windows replay with unseen families, explicit absence and ambiguity, memory counters and latency. Require a real task gain without an increase in wrong proposals before considering deployment.
