# First visual grounding pilot

The first test measures first-choice accuracy on the two city corrections that confused the base model. The same always-on field check and text-only recovery protect every write. Two passes cover the four existing layouts twice. The baseline was 28/32 correct before recovery, 32 verified writes, 774.83 ms median latency and 4,109 MiB board-wide peak. See [the baseline notes](../docs/STATUS.md).

## Experiment

- Start from the pinned Qwen3.5-4B checkpoint used by the training package. Apply BF16 LoRA on Ampere or newer hardware and FP16 LoRA on the T4 to the language MLP projections. On the T4 only layers 24–31 receive updates. The other adapters retain their zero initial contribution for compatibility with the loader. Use rank 16, alpha 32, a learning rate of 0.00005 and one shuffled pass over 640 synthetic examples.
- 384 examples focus on changing a populated field, usually a city. Add status messages as distractors. The other 256 examples split equally between ordinary edits and ASK. Keep the actual Windows screenshots and shipping/billing examples out of training.
- Start with 32 examples on GPUs over 65 GiB, 16 over 30 GiB, 8 over 18 GiB and 4 on the T4, halving after a CUDA out-of-memory error. Record GPU memory and utilization every two seconds. Check the 15-minute training budget between steps. The one-hour runtime cap also covers downloads and evaluation.
- Compare exact teacher-forced token matches on the same 64 development examples before and after. This is a diagnostic. The primary outcome is first-choice accuracy in the Windows harness.
- Convert only the LoRA weights to FP16 GGUF. Keep the existing quantized base and projector in an isolated Ollama directory. The baseline files remain unchanged. See [llama.cpp adapter conversion](https://github.com/ggml-org/llama.cpp/blob/master/convert_lora_to_gguf.py). The tested Ollama version warns that LoRA support is deprecated.

## Entry points

Use the repository root. The local runtime additionally needs gguf 0.19.0 and safetensors 0.8.0. Local artifacts are ignored by Git.

- Run `python -m training.notebook` to build the standalone browser fallback under `training/output`. It requests an A100, uses public model files and downloads one ZIP at completion. Start `python -m training.watch_result` before running the notebook to watch for that new file in the Windows Downloads directory.
- For CLI operation use one named GPU session, run `training/cloud_setup.py` through Colab exec, then run `python -m training.finish_ground SESSION OUTPUT_NAME` on the Windows host. The host uses WSL, submits the training code, retrieves the adapter, requests teardown and invokes the comparison. Use one route per run.
- To repeat a comparison on an extracted run, use `python -m training.compare training/output/OUTPUT_NAME`. The two runs open an isolated Tk window. Ctrl+Alt+F10 stops the form and cancels further edits. Keep the machine awake with the desktop unlocked. For the text-only test the startup RAM threshold is 1,000 MiB with a continuous 665 MiB active-draft floor. Speech mode retains the 1,400 MiB startup requirement.
- Look for `run.json`, `gpu.csv`, `draft-0.json`, `draft-1.json` and `comparison.json` in the output directory. Check run status for a partial pass and compare attempts as well as hits. A blocked edit can terminate a draft early. No claim of improvement follows from GPU activity or model loading alone.
