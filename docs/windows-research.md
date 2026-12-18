# Windows mouse control on a 6 GB RTX 2060

Research checked 17 December 2026. The numbers below are publisher results and file sizes. No local model, VM, or training run was performed for this note.

**Try GUI-Owl 1.5 2B Instruct first.** Give it an image and one target from the approved plan. Have it propose a location, then validate the point against the current window and verify the result of one action. Its authors report 57.8% on high-resolution target localization and 25.8% on complete Windows tasks. Those scores justify testing a second crop and retaining independent checks on every click. [Technical report, tables 1 and 4](https://arxiv.org/html/2602.16855v1)

## Which weights to compare

ScreenSpot-Pro measures whether a predicted point lands inside the requested control. Windows Agent Arena (WindowsAA) scores the state after an interactive task. OSWorld-Verified is a separate suite. Both the single-pass and zoom columns below refer to ScreenSpot-Pro. Values come from the [authors' report](https://arxiv.org/html/2602.16855v1) and [model card](https://huggingface.co/mPLUG/GUI-Owl-1.5-2B-Instruct). No quantized checkpoint is assumed to reproduce them.

| GUI-Owl 1.5 Instruct, MIT | Single pass | With zoom | WindowsAA | OSWorld-Verified | Proposed use |
|---|---:|---:|---:|---:|---|
| [2B](https://huggingface.co/mPLUG/GUI-Owl-1.5-2B-Instruct) | 57.8% | 70.4% | 25.8% | 43.5% | First local candidate |
| [4B](https://huggingface.co/mPLUG/GUI-Owl-1.5-4B-Instruct) | 66.8% | 75.6% | 29.4% | 48.2% | Local challenger if memory permits |
| [32B](https://huggingface.co/mPLUG/GUI-Owl-1.5-32B-Instruct) | 72.9% | 80.3% | 44.8% | 56.5% | Offline teacher on a larger machine |

The reported 2B zoom result beats the 4B single pass by 3.6 percentage points on this benchmark. Test whether the extra pass is worthwhile for small icons. On ScreenSpot-Pro's Office slice, the 2B model scores 79.6% for text and 45.2% for icons in one pass. On the Windows portion of MMBench-GUI-L2 it scores 82.28% on basic tasks and 47.79% on advanced tasks. [Report, tables 3 and 4](https://arxiv.org/html/2602.16855v1)

Other useful controls for the comparison are listed below. These are separate evaluations with different prompts and runtime settings.

* [UI-Venus 1.5 2B](https://huggingface.co/inclusionAI/UI-Venus-1.5-2B) is an Apache-2.0 alternative with 57.7% on ScreenSpot-Pro. A [community conversion](https://huggingface.co/noctrex/UI-Venus-1.5-2B-GGUF/tree/main) includes Q5_K_M and an F16 projector. The card emphasizes mobile task completion. Measure Windows performance separately.
* [Microsoft GUI-Actor 2B](https://huggingface.co/microsoft/GUI-Actor-2B-Qwen2-VL) is an MIT grounding model with a dedicated attention head. Its card reports 36.7% on ScreenSpot-Pro and 41.8% with a separate verifier. Use its own inference code to compare candidate locations. A plain text decoder would omit its action head.
* [Microsoft OmniParser v2](https://huggingface.co/microsoft/OmniParser-v2.0) can propose visible regions for a verifier. The authors mark the new `icon_detect_v3/model.pt` as MIT and the original `icon_detect` as AGPL-3.0. Record the exact detector used. Region detection alone cannot decide which action satisfies a request.

## Local inference experiment

The [original 2B safetensors file](https://huggingface.co/mPLUG/GUI-Owl-1.5-2B-Instruct/tree/main) is 4.26 GB. The official [deployment example](https://huggingface.co/mPLUG/GUI-Owl-1.5-2B-Instruct) targets a large server GPU. For this PC, try one of these **matched pairs** from the community GGUF conversions. Pin the repository revision and both file hashes before comparing runs.

| Repository | Language weights | Vision projector | Combined files, decimal GB |
|---|---|---|---:|
| [2B conversion](https://huggingface.co/mradermacher/GUI-Owl-1.5-2B-Instruct-GGUF/tree/main) | `GUI-Owl-1.5-2B-Instruct.Q5_K_M.gguf` | `GUI-Owl-1.5-2B-Instruct.mmproj-f16.gguf` | 2.08 |
| [2B conversion](https://huggingface.co/mradermacher/GUI-Owl-1.5-2B-Instruct-GGUF/tree/main) | `GUI-Owl-1.5-2B-Instruct.Q8_0.gguf` | Same 2B F16 projector | 2.65 |
| [4B conversion](https://huggingface.co/mradermacher/GUI-Owl-1.5-4B-Instruct-GGUF/tree/main) | `GUI-Owl-1.5-4B-Instruct.Q4_K_M.gguf` | `GUI-Owl-1.5-4B-Instruct.mmproj-f16.gguf` | 3.34 |

Disk size excludes runtime buffers, image processing, key/value cache and desktop GPU usage. Try a recent CUDA build of [llama.cpp with multimodal support](https://github.com/ggml-org/llama.cpp/blob/master/docs/multimodal.md). A proposed smoke test from the folder containing the files is

```powershell
llama-server -m GUI-Owl-1.5-2B-Instruct.Q5_K_M.gguf --mmproj GUI-Owl-1.5-2B-Instruct.mmproj-f16.gguf --host 127.0.0.1 --port 8080 -c 4096 -np 1
```

Start with one image per request, deterministic decoding and a 128-token response cap. Test the same target in two different locations to check that the image actually changes the answer. Record model and projector load, actual GPU offload, peak VRAM, cold start, and warm median and p95 latency including capture and verification. If memory runs out, try a smaller crop or `--no-mmproj-offload` and measure latency again. Treat 4B as a separate experiment.

### Turn a screenshot into a candidate point

1. Capture the approved window in physical pixels. Record its identity, frame ID, origin, width, height, DPI and any crop. For a native Windows adapter, [per-monitor V2 awareness](https://learn.microsoft.com/en-us/windows/win32/hidpi/high-dpi-desktop-application-development-on-windows) exposes raw display pixels. The [virtual desktop](https://learn.microsoft.com/en-us/windows/win32/gdi/the-virtual-screen) can have negative coordinates. Keep browser CSS coordinates separate from screen pixels.
2. Follow the [official grounding evaluator](https://github.com/X-PLUG/MobileAgent/blob/main/Mobile-Agent-v3.5/grounding_and_kb/eval_grounding_benchmarks.py). Its system prompt defines a `computer_use` tool limited to `mouse_move` and `left_click`. The user message puts the image before the target text. Preserve aspect ratio. Its Qwen3-VL path uses a 32-pixel grid and permits up to 9,800 image tokens. A smaller local starting budget of 1,280 × 736 uses approximately 920 image tokens under that formula. Record actual runtime token counts. The local budget differs from the published evaluation.
3. Expect a single structured proposal such as `<tool_call>{"name":"computer_use","arguments":{"action":"left_click","coordinate":[500,250]}}</tool_call>`. The [authors specify a 0–1000 coordinate scale](https://github.com/X-PLUG/MobileAgent/blob/main/Mobile-Agent-v3.5/README.md). Reject malformed, multiple, unapproved and out-of-range actions. Treat missing targets as abstentions. Never turn a parse failure into a click at the origin.
4. With an unpadded crop of original dimensions `W × H` at physical origin `(L,T)`, map `x = L + min(W-1, floor(u*W/1000))` and likewise for `y`. Undo padding first if present. For a tiny control, repeat on a full-detail crop around the first proposal and map the second point using that crop's origin. Reject disagreement about the target. This is a proposed implementation of the report's zoom idea.
5. Confirm focus, window bounds, target and frame freshness immediately before acting. Execute at most one approved action and recapture to verify the expected state change. A move never implies a click. Test drags with a separate controller that validates press, path and release, including release on cancellation. Keep the existing browser workspace isolated while testing native control in a disposable VM.

## Data and preprocessing

| Primary source | What the release contains | Proposed use |
|---|---|---|
| [ServiceNow/GroundCUA](https://huggingface.co/datasets/ServiceNow/GroundCUA), MIT | Real screenshots across 87 software platforms. SHA-256 pairs each image to element text, categories and pixel boxes `[x1,y1,x2,y2]`. | Start with one relevant app. Pair an unambiguous target description with a point inside its visible control. Retain the whole box for scoring. |
| [ServiceNow/VideoCUA](https://huggingface.co/datasets/ServiceNow/VideoCUA), MIT | About 10,000 tasks, 55 hours of 30 fps desktop video across 87 apps. Per-app archives include task instructions and timestamped event logs. | Extract the frame immediately before each action. Group clicks by count, preserve drag endpoints and scroll direction, and verify alignment by overlaying a sample. The example's platform field names an app, so check OS separately. |
| [Cianmcnally/cursor-streams](https://huggingface.co/datasets/Cianmcnally/cursor-streams), CC BY 4.0 | Windows and Linux recordings with click timing, pointer tips, crop origins, and session quality metadata. This derivative requests attribution to the original three corpora too. | Use for motion timing and release detection. Exclude incomplete presses and coarse timing from positive drag examples. Cursor boxes describe the pointer itself. Cursor-centered crops leak target location for a grounding test. |
| [xlangai/AgentNet](https://huggingface.co/datasets/xlangai/AgentNet/blob/160bab0c10bedaaee3ab10a66d691c4bcb9adc81/README.md) | 22,600 human tasks spanning Windows, macOS and Ubuntu. Trajectories include synthesized reasoning and PyAutoGUI-like labels. The card lists MIT and also says research and education only. | Keep separate pending clarification for product use. For research, parse known action literals as data, discard unsuccessful or redundant steps and verify coordinate units. Never execute dataset code. |
| [ScreenSpot-Pro](https://huggingface.co/datasets/likaixin/ScreenSpot-Pro), MIT | High-resolution professional UI tasks including Windows 11, PowerPoint, AutoCAD and Blender. | Reserve for evaluation. Report Windows-only, text and icon slices separately from the full benchmark. |

Split by recording, task family and application before cropping or augmentation. Deduplicate similar screens across sources, especially VideoCUA and Cursor Streams. Keep the original geometry and provenance alongside each transformed example. Add absent, disabled, ambiguous and occluded targets from controlled fixtures. Train abstention explicitly. Exclude private screenshots and typed secrets.

## Windows reinforcement learning and evaluation

[Microsoft Windows Agent Arena](https://microsoft.github.io/WindowsAgentArena/) originally released 154 Windows tasks with script-based terminal rewards, including Paint, Notepad, Explorer, browsers and LibreOffice. Its [MIT repository](https://github.com/microsoft/WindowsAgentArena) describes local Docker deployment with WSL 2 or Linux, a Windows 11 VM, and a roughly 30 GB golden snapshot. The Windows evaluation ISO carries separate terms and a 90-day evaluation period. The supplied baseline has API dependencies. Use a local policy adapter for offline tests.

For repeated resets, [CUA-Lite's WAA wrapper](https://github.com/cua-lite/cua-lite/blob/main/lite/gym/envs/waa/README.md) exposes the original evaluators through `gym.make("waa@<task_id>")` and starts a disposable VM on reset. Its 154 extra no-context variants reuse the underlying tasks. It specifies Linux x86-64, Docker access to writable `/dev/kvm`, at least 8 GB RAM and 80 GiB free disk. Check those prerequisites before scheduling runs. The [framework's GRPO training examples](https://github.com/cua-lite/cua-lite) use Slime and environment servers. Treat that as a separate infrastructure decision.

Recommended sequence for this hardware

1. **Baseline first.** Compare 2B Q5, 2B Q8 and 4B Q4 on identical held-out images with one pass and optional zoom. Record point-in-box accuracy, wrong clicks on absent targets, abstentions, latency and peak VRAM. Repeat at 100%, 125% and 150% display scaling with small icons and duplicate labels.
2. **Train the smallest component that fails.** If the correct control is among several candidates, freeze the model and train a lightweight ranker on box hits and nearby wrong controls. If candidates miss the target entirely, compare better crops before considering supervised adapter training on a larger GPU. Retest the exported quantization.
3. **Use independent rewards.** For new, private VM tasks score exact saved content, changed field or completed drawing from guest state. Train a retry, crop or abstain decision policy first. Cap attempts and count unintended changes separately. Keep public WAA tasks out of training and report any restricted mouse-only subset with task IDs, step limit and denominator.
4. **Check end-to-end behavior.** Restore the same snapshot per trial. Log completion, wrong-window attempts, retries, total elapsed time, interrupted drags and recovery. Distinguish an environment setup failure from a policy failure. Retain the safer baseline if localization gains fail to improve verified task completion.
