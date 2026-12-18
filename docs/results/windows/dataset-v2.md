# Windows visual control dataset v2

**Prepared, awaiting a manual start.** This comparison trains the local visual button verifier. Windows UI Automation still chooses the app and proposed action. The verifier sees a target name and four cropped choices. It can refuse a proposed click. Training does not send mouse events or run a Windows VM.

## Dataset

[Packaged corpus](../../../training/controls-v2.tar.gz) · [Manifest](manifest-v2.json) · [Previous T4 results](README.md)

| Split | Pairs | Views | Fluent tiles | Real app crops | Distinct target names in pool |
|---|---:|---:|---:|---:|---:|
| Training | 65,536 | 131,072 | 4,949 | 2,195 | 3,430 |
| Validation | 2,048 | 4,096 | 441 | 408 | 428 |
| Test | 4,096 | 8,192 | 515 | 560 | 584 |

* [Microsoft Fluent System Icons](https://github.com/microsoft/fluentui-system-icons) from `@fluentui/svg-icons` 1.1.348 supply dark and light icons. The archive includes the [Microsoft license](https://github.com/microsoft/fluentui-system-icons/blob/main/LICENSE). One size per style is rendered, keeping all variants of each first-word family together.
* [GroundCUA](https://huggingface.co/datasets/ServiceNow/GroundCUA/tree/5d6845b0116029d46ec762e734701c5b8ce207c3) by [Feizi et al.](https://arxiv.org/abs/2511.07332) supplies the annotated desktop images. The builder sampled 16 screens each from 15 applications, matched annotation files to screenshots, filtered button, menu and navigation boxes by size, contrast and label, and kept at most three crops per app and name. The archive contains small tiles, coordinates, source IDs and hashes. Full downloaded screenshots remain local.
* Ten apps feed training. Krita and Arduino IDE are reserved for validation. FreeCAD, Gedit and Darktable form the test set. Deduplication uses a quantized 16 × 16 grayscale fingerprint across splits. Similar controls, synonyms and shared labels may still occur. Public source screens span desktop environments. These are composed two-view decisions, not recorded Windows sessions.
* All 45 previous Windows controls remain outside the v2 optimizer. Each supplies one present and one absent reference case. These familiar fixtures are regression checks. The new app holdouts provide a separate generalization check.

The four choices in each view come from one source. 48,996 training pairs use the same application or icon family throughout. Each refresh changes the ordered candidate set. The training episodes include 40,693 with a target in both views, 8,334 with a late target, 8,198 with an ambiguous duplicate followed by a unique match and 8,311 missing in both views. Duplicate cases reuse the same tile. A few real labels can be noisy or visually equivalent. A label audit verifies exact agreement with the annotation names, but cannot establish semantic accuracy by itself.

## Paired training

Use [GUI-Owl 1.5 2B](https://huggingface.co/mPLUG/GUI-Owl-1.5-2B-Instruct/tree/528ceaec795bbfbe6103bd79e03db849feadfb24) in BF16. Freeze vision and adapt the upper 16 language layers with rank 32 LoRA on attention Q, V and output plus MLP up and down projections. Each optimizer update covers 128 pairs, or 256 images. One 16,384-pair supervised warm-up gives both branches the same adapter, optimizer moments and GPU random state. Each branch then sees the remaining 49,152 pairs in the same order with the same cosine learning-rate decay.

* The supervised branch uses cross-entropy on both views.
* The reward branch evaluates the exact two-decision policy return plus a 0.35 cross-entropy term. A correct selection earns 1 and a wrong selection costs 3. Abstaining on the first view costs 0.12 and allows one refresh. A final safe handoff earns 0.75 when still missing and loses 0.5 when the target is available. There is no automatic retry of an applied action.
* Review per-episode unsafe actions, completed tasks including safe handoffs, false refusals, group breakdowns, held-out app results, native regressions and the blank-image control. The report also scores every view independently, including second views a successful first choice would skip. No checkpoint is promoted automatically.

## Hardware and launch

`Run AakashDive Colab.cmd` first runs an offline preflight. Answering Y is the explicit start. The launcher tries H100 then A100 for up to six rounds, five minutes apart. Successful allocation consumes compute units. Allow up to three hours for the worker plus allocation, transfers and cleanup. See [launcher details](README.md#manual-comparison-launcher).

After launch the trainer caches text tokens and keeps the tile atlas on the GPU. It assembles fixed 512 × 128 strips and checks the fast input layout against the original processor. GPU probes measure forward and backward throughput without optimizer steps. On devices with at least 70 GiB the largest candidate is 128 pairs, otherwise 64 pairs. The search halves down to four pairs, drops out-of-memory candidates, and picks the fastest below 82% of device memory allocated by PyTorch. Gradient accumulation keeps the training comparison matched.

Results in `training/output/aakash-<gpu>-<id>` include `metrics.json`, `gpu.csv`, a manifest, logs and adapter weights. Review throughput, peak memory, utilization and power together. Sampled utilization can miss short stalls. Actual speed and utilization require a hardware run. At the time limit the worker attempts to return completed stages. A disconnect can lose partial work.

## Rebuild and checks

The launcher uses the packaged archive directly. Rebuilding is optional. The data scripts require Pillow 11.3.0 and resvg-py 0.5.0, plus the reviewed native panels under `training/generated/windows`. The fetch step uses the public network. None of these commands requests a Colab runtime.

```powershell
.venv\Scripts\python.exe -B -m training.fetch_controls
.venv\Scripts\python.exe -B -m training.controls_data
.venv\Scripts\python.exe -B -m unittest training.test_controls training.test_owl_colab
wsl -d Ubuntu -- python3 training/owl_colab.py
```

A changed source or renderer may change the manifest. Review the resulting images, annotations and hashes before updating the pinned digest. The launcher verifies every split, label, fingerprint and file digest before it can request a GPU.
