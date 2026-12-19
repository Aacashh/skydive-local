# Desktop practice and reward training

This is a separate experiment from the GUI-Owl v3 button verifier. The old simulator used a fixed Calculator, Notepad and Paint sequence. The new experiment asks for the next action from a rendered desktop, the current utterance, the foreground app, a pinned browser and recent action receipts.

## Model and data

[DeskForge-Qwen3.5-4B](https://huggingface.co/docling-project/DeskForge-Qwen3.5-4B/tree/72337e2fe9e8489ee324c40ea16da49d14b480ff) already has desktop GUI grounding and next-action supervision. Its 4B backbone fits a single L4 in BF16 for this LoRA configuration. [Sico-GUI-2B](https://huggingface.co/microsoft/Sico-GUI-2B) is newer but targets Android. [GUI-Owl 1.5](https://huggingface.co/mPLUG/GUI-Owl-1.5-2B-Instruct) remains the smaller local verifier. The old and new adapters do not share weights or an action vocabulary. There is no measured Windows comparison yet.

Six [Mistral 5 Flash](https://docs.mistral.ai/models/mistral-5-flash) calls generated 428 spoken command variants across ten intents and 72 synthetic lists. The generator uses only a task description. Before importing the simulator or running its tests, restore the local corpus at `training/turns.json`. Git ignores this file. A regenerated corpus changes the experiment and cannot reproduce the original baseline. Running `python -m training.turn_seeds` with a configured key spends API credits and replaces the corpus. Keep a copy before regenerating.

[desk_env.py](desk_env.py) selects a different bank slice for each split (approximately 75/12.5/12.5 percent) and randomizes the app stack, browser, item values, toolbar, pointer position, timing faults and workflow. Test uses a different color theme. Phrasing can still be very similar across splits. The simulator supplies one instruction at a time. Some episodes include a change of mind or cancellation. The model sees eight lettered click targets plus refresh and stop. The environment can hit-test any pixel, but the trained policy chooses target centers. Text is inserted by the simulator from the dictated values. It does not learn free-form dictation, arbitrary pointer trajectories or the Windows keyboard.

## Learning and evaluation

* Freeze vision and the lower language layers. Adapt upper attention and MLP projections at rank 16. Warm up for 256 supervised updates of eight decisions each at 8e-5.
* Run 192 on-policy updates of eight episodes each at 1.5e-5. Sample actions, execute them, and recompute their log probabilities against discounted returns with a moving baseline, a 0.25 supervised term and a 0.01 entropy bonus. Replay up to two difficult training seeds per update using the current policy. Keep the last 512 failure seeds.
* Verified completion earns 4, progress 0.2 and a necessary handoff 1. A wrong edit or ignored cancellation costs 3. Recoverable misfocus costs 0.35, no effect 0.30, refresh 0.12 and a withheld stale click 0.04. An early stop or timeout costs 1. The episode limit is three actions beyond the requested steps.
* Compare greedy warm and reward policies on the same 64 development episodes. The reward policy also runs on 128 held-out episodes. Report completions, correct handoffs, abandoned tasks, unsafe actions and timeouts separately. These results describe the simulator. They are insufficient to authorize live model input.

## Running from the project root

```powershell
.\.venv\Scripts\python.exe -m training.desk_colab
.\.venv\Scripts\python.exe -X utf8 -u -m training.desk_colab --start
```

The first command runs preflight only. The second requests a paid runtime. It prefers A100 80 GB, A100 40 GB, then L4 for up to 24 rounds with 15 minutes between requests. When Colab exposes only A100, it accepts either capacity before falling back to L4. It stops on auth or billing errors and releases the assigned session on exit. The kernel also has a 3-hour 15-minute release watchdog. Keep the host running for checkpoint downloads and final collection.

Artifacts live in `training/output/<session>/`. The launcher uploads an explicit source and data bundle without API keys or desktop data. It periodically checks and copies `checkpoint.zip`. The final `output.zip` contains adapters, evaluation metrics, training logs, replay seeds and synthetic trajectories. To continue a reward-stage checkpoint in a new round, add `--parent <session>`. The next round initializes from the reward adapter and hard seeds, resets the optimizer and baseline, skips supervised warm-up and evaluates the starting policy again. It never trains on live user activity or automatically deploys a checkpoint.

## GPU tuning for Experiment 2

Run `python -m training.run_experiment_v2` for preflight. Add `--start` for smoke and full training on one runtime. The WSL launcher retries indefinitely by default. Both use the same accelerator preferences and cooldown.

Each phase benchmarks BF16 training and greedy inference independently on training views. The trainer reserves 15% of free VRAM for longer prompts and optimizer state. Training and rollout use the same microbatch, capped at eight to preserve the update size and log-probability checks. Evaluation can batch up to 128 views. Inspect `metrics.json` under `gpu_profile` for benchmark throughput and peak allocation. The worker samples utilization, memory and power in `gpu.csv` every five seconds.
