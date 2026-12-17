# A fully local Windows computer-use assistant

The Windows prototype now runs speech, capture and Qwen vision together and has completed the text-driven draft fixture. See [the implementation](../../README.md), [latest results and open gaps](../STATUS.md), [training experiments](../../training/README.md) and [combined benchmark](../../BENCHMARK.md). The component probes below describe an earlier stage.

**Implementation and research plan · 17 December 2026 · RTX 2060 laptop**

Build an open-source Windows assistant that can listen while it works, interpret a changing screen, make and verify edits, take a correction and stop immediately on physical input. The first release targets English voice and text, a single selected window, local-only inference and explicit control over writes. Colab is optional for training. This folder contains the plan and measured component probes. It does not contain a finished desktop app or trained adapter.

## Start here

Use the already installed **Qwen3.5 4B Q4_K_M** for decisions, **streaming Zipformer on the CPU** for speech, and **Windows UI Automation plus targeted image crops** for perception. Give the model a small set of meaningful operations. Let ordinary code move the pointer, compute curves and compare the actual result with the request. Keep the input broker and Stop independent of inference.

The strongest idea to test is **how much useful work survives a correction**. Suppose the user says “fill the shipping city with Pune … actually Mumbai.” Locate the field while they speak. If only the value changes, reuse the field search. If a banner shifts the form, keep the goal and recompute the coordinates. Prepare the next step while the previous one is being verified. Commit only an authorized, current edit. [The experimental design](04-actions-and-workflows.md) tests this against fixed rules and full replanning.

### What the laptop actually did

| Observation | Decision |
| --- | --- |
| The installed 4B model and its projector loaded on the RTX 2060. Three warm text-only choices took 270, 277 and 286 ms. The successful cold request took about 193 s. | Start a resident worker and verify readiness with a real inference. Test 2B if the combined workload fails. |
| Host RAM fell to 925 MiB available. The short probe stopped before testing images. | The [combined run](../../BENCHMARK.md) later tested simultaneous speech, capture and inference with the cache restricted. |
| English Zipformer used about 9% of clip duration for recognition in a synthetic replay. Both speech models misheard “Pune.” | Prepare targets on partial speech, review exact values and support typed corrections. |
| [LoyalAI’s 27B file](https://huggingface.co/LoyalAI/loyal-6gb) needs 5,878 MiB before runtime overhead. Only 5,434 MiB was free at the first sample. | Use the original [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) as a Colab teacher. Measure which task skills transfer to the resident model. |

See [the probe record](09-local-probes.md) for raw numbers, caveats and a rerunnable choice test. The probes used synthetic inputs and ran separately. No desktop actions were issued and no Colab credits were spent.

## Reading map

| File | What it answers |
| --- | --- |
| [01 · Prior art](01-prior-art.md) | What OpenAI disclosed, how far Open Skydive already goes, which routes can send data off-device and which code to reuse |
| [02 · Laptop and model selection](02-laptop-and-models.md) | Exact files, memory arithmetic, 2B/4B/9B comparison, compression limits and qualification rules |
| [03 · Windows runtime](03-windows-runtime.md) | Windows APIs, processes, speech events, bounded GPU work, focus, coordinates and feedback |
| [04 · Actions and workflows](04-actions-and-workflows.md) | Experimental contribution, typed tool contract, form correction, persistent drawing and evidence-based tasks |
| [05 · Data](05-data.md) | Where to obtain computer-use data, how to generate owned trajectories, label revisions and prevent leakage |
| [06 · Training and export](06-train-and-export.md) | Colab pilot, teacher filtering, SFT, preference tuning, RL, credit controls, quantization and parity checks |
| [07 · Safety and Stop](07-safety-and-stop.md) | Independent emergency controls, authorization, input races, partial effects, offline boundaries and release blockers |
| [08 · Implementation and evaluation](08-build-and-evaluate.md) | First three pull requests, milestones, controlled comparisons, success criteria and fallback decisions |
| [09 · Local probes](09-local-probes.md) | Actual local timings, failed attempts, hardware limitations and reproduction notes |

## What the first demo must prove

1. **Draft.** Fill the shipping fields despite duplicated labels. Accept a corrected city, notice a shifted postal field, read back the exact values and leave the form unsubmitted.
2. **Create.** Draw a house with aligned windows. Change the roof color and move one window without damaging the rest. Prove persistence in an editable canvas. Separately demonstrate physical strokes in a disposable Paint document.
3. **Reason.** Inspect a changing quote table, identify the cheapest option that satisfies a condition and copy only verified details into a draft. Hold the answer outside the model.
4. **Yield.** Stop mid-stroke, pause when focus changes and reject any late inference result. Rerun with network access blocked and verify no attempted remote fallback.

[OpenAI describes](https://openai.com/index/meet-skydive/) continuous audio and desktop video during actions. Its exact training recipe and latency on this hardware are unknown. [Open Skydive](https://github.com/Valen-Team/open-skydive) already includes iterative editing and a local model route. Use it as the comparison client. An original native implementation gives us control of memory, input authorization and measurement.

## When to expand beyond the demo

Only spend training credits after M0–M4 reveal repeatable decision errors. Keep new behavior behind independent tests. First add a native app and a second form engine with unseen layouts. Then allow the user to approve a source and a destination window separately, with a preview of the exact data crossing between them. Use a per-window permission and fresh focus check for each exchange. For longer tasks keep an explicit list of verified subgoals and reopen only the failed step. Introduce a learned visual pointer only if crop-based grounding is the measured bottleneck.

A faster GPU can later host a larger policy or a dedicated streaming multimodal model. Keep the same verifier, Stop tests and held-out tasks. That makes it possible to tell whether extra compute improves the user experience. No claim of Skydive speed, general 27B equivalence or research priority follows from this design.
