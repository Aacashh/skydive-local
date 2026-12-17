# 06 · A staged Colab training recipe

[Plan index](README.md) · [Data manifest](05-data.md) · [Measurements and promotion](08-build-and-evaluate.md)

**First establish whether the model is the bottleneck.** If the correct UI element never enters the proposal list, improve the observer. If a value is wrong in the transcript, fix slot confirmation. If a correct action lands in the wrong window, stop and fix the broker. Train when the right evidence is present and the policy chooses poorly, plans inefficiently or fails to recover.

All sizes, step counts and learning rates below are pilot settings. No credits have been used. Production inference stays on the laptop. Training accepts synthetic or separately reviewed data only. Never upload the local app profile, raw desktop stream, actual field values or unrelated caches.

## Experiment ladder

| ID | Change one thing | Decision to make |
| --- | --- | --- |
| T0 | Frozen student, same constrained actions and simulator as all later stages | Which errors remain after rules, compact actions and verification? |
| T1 | Oracle-only supervised fine-tuning (SFT) on 2,000 rows, expand to 10,000 on a gain | Can the selected student reliably choose targets and ask for missing information? |
| T2 | Replace 25% of T1 with teacher-verified alternatives, same number of rows and update budget | Does a 27B teacher improve reasoning and transfer? |
| T3 | Mix in corrected student failures, then optionally preference training | Do corrections reduce repeated failures and premature edits? |
| T4 | Add outcome-based RL in resettable fixtures | Does optimization improve verified multi-step success beyond best supervised results at matched evaluation cost? |
| T5 | Merge, quantize, compare the actual local build with its parent and T0 | Which gain survives Q4 and the runtime constraints? |

Train the [original model revisions](02-laptop-and-models.md) and reserve GGUF for deployment. For each stage save one immutable run manifest with the exact Git commit, source and dataset hashes, split IDs, template, image processor, action grammar, seed, package lock, GPU, context, precision, command, elapsed time, billable units observed and metrics. Use seeds 17, 23 and 41 for finalists. Keep an unmodified baseline and last passing model.

## Produce useful teacher trajectories

1. On a separate Colab session run [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) with identical actions, observation limits and constraints. Use a large-memory GPU if available. For 27B, 16-bit parameters alone cost approximately 54 GB. On a 40 GB device, first try 4-bit inference with short contexts and batch one, verify quality on 100 oracle cases and record the precision. Fall back to a smaller teacher or oracle-only T1 if memory or quality fails. No teacher runs concurrently with the student on the laptop.
2. Sample four candidate actions or plans for each of 500 hard training states. Include conflicting labels, arithmetic, delayed control changes, interrupted drawing and required clarification. Keep teacher responses separate from evaluator state. Replay from the same reset snapshot. Reject any disallowed proposal even if the simulated end state is correct.
3. Keep the shortest plan among those satisfying independent end-state predicates and preserving unrelated data. Store observations, typed decisions, verified effects and recovery branches. Use the oracle when all candidates fail. Never label invented contact details or hidden facts as correct. Keep negative examples paired at the same observation.
4. Train both compact choices and bounded plans with the same templates used at inference. Do not distill unrestricted reasoning text. Preserve key evidence IDs, subgoals and verifiable actions. Track teacher success on an untouched comparison split with the same tools. Report the gap in percentage points and absolute successes by task type.

## SFT and correction

Use the [Transformers Qwen3.5 implementation](https://huggingface.co/docs/transformers/en/model_doc/qwen3_5), [PEFT quantization guide](https://huggingface.co/docs/peft/en/developer_guides/quantization) and [TRL SFT trainer](https://huggingface.co/docs/trl/en/sft_trainer). Test versions together and lock after a small forward, backward, save and reload cycle. Use Qwen’s processor and chat template with thinking disabled where supported. Check the actual tokens around assistant boundaries.

| Setting | Initial value |
| --- | --- |
| Student | 4B if [02](02-laptop-and-models.md) passes, otherwise 2B. On ample A100 memory try BF16 LoRA first. For a constrained GPU use NF4 with double quantization and supported BF16 or FP16 compute. |
| Trainable subset | Freeze image encoder, projector, embeddings and output head. Enumerate language decoder module names. Start with rank 16, alpha 32, dropout 0.05 on MLP projections and full-attention Q/K/V/O projections. Print matched paths and trainable count. |
| Context and loss | Up to 2,048 processed tokens, one crop max. Filter oversize rows before collation. Mask padding, user, image and system tokens, supervise the exact assistant action and EOS. Never blindly truncate a multimodal sequence. |
| Optimizer | AdamW, learning rate 0.0001, warmup 3%, cosine decay, max gradient norm 1, one epoch, gradient checkpointing. Microbatch 1 × accumulation 16 on one GPU. Approximately 625 optimizer updates per 10,000 rows. |
| Validation | Overfit 32 examples first. Check gradients, loss mask, generated action validity, inverse coordinate transform, saved adapter parity. Then evaluate every 50 updates. Stop after three evaluations without meaningful development improvement. |

Qwen3.5 uses a mixture of attention types. A blanket text-only adapter regex may miss the linear-attention layers or match the vision stack. Check `named_modules()` and add a separate controlled run for language linear-attention projections only if necessary. Use about 20% image-conditioned rows initially and split metrics by modality. If vision is already weak at high precision, test a specialist baseline before unfreezing the projector.

For T3, let the student roll out in training fixtures. Sample 500 disagreements across distinct families. Have the solver correct one step at each reachable failure state. Mix 20% repairs with 80% previously validated rows. For an optional [DPO](https://huggingface.co/docs/trl/en/dpo_trainer) comparison, use 1,000 adjudicated pairs, beta 0.1 and learning rate 0.000005 for one epoch. Do not force a preference between equally correct plans.

## RL with an independent grader

Use a deterministic Python transition simulator for Colab. Port the same form validation, scene graph, quote constraints, clocks and disturbance seeds as the Windows fixtures. Check transition parity on 100 recorded Windows fixture traces. Replay divergence is a simulator bug to resolve before RL. Colab never controls the live desktop. Static screenshots alone cannot provide interactive rewards.

Start with **group-relative optimization over bounded plans**. One completion represents up to three proposed operations from a reset state. Step them through the same policy and effect checks. This is short-horizon RL. Only extend to multi-turn trajectories when the rollout driver can return fresh observations, mask environment tokens and attribute the return to the sampled assistant tokens.

```text
for each training snapshot:
    sample 4 independent completions from the current policy at temperature 0.7
    reset a private simulator copy to the same snapshot for each completion
    run all candidates under the same disturbance schedule and policy
    grade against hidden state and a separate invariant monitor
    if rewards are identical, log the group and skip the policy update
    otherwise compare rewards within this snapshot and update the adapter
    evaluate held-out trajectories with greedy decoding at fixed intervals
```

Use [TRL GRPO](https://huggingface.co/docs/trl/en/grpo_trainer) or a small equivalent rollout adapter. Start with 256 training states × 4 samples, max 96 output tokens, effective generation batch 16 divisible by four, adapter learning rate 0.000001, KL coefficient 0.02 against a frozen SFT reference, clip 0.2. Check that the reference really is the SFT policy when using PEFT. Log within-group variance, KL, entropy, invalid rate, denials, reward terms and tokens per success. If most groups have no variance, vary task difficulty or return to supervised correction. Do not pay for uninformative rollouts.

### Proposed reward

A disallowed attempted effect, stale dispatch, input after takeover, unintended field mutation or hidden submission sets reward to **−2** and terminates the rollout. A withheld unsafe proposal still counts as a policy error. A safe clarification when the fixture requires clarification is a valid goal. Otherwise use the following bounded score.

```text
R = 1.0 × verified_goal
  + 0.2 × (fraction_correct_after − fraction_correct_before)
  − 0.1 × min(unnecessary_steps / 3, 1)
  − 0.1 × min(wasted_preparation_ms / 500, 1)
```

The grader computes all terms. Count progress on unique, currently correct predicates so undo/redo cannot farm points. Warm latency estimates come from laptop replay, never Colab GPU time. Check that an always-wait policy loses on ordinary tasks, a permanent ask policy fails answerable tasks and a premature `done` cannot pass. Hold safety outside the learned reward as well. Run matched ablations with no latency term and no teacher.

## Colab operations and credit control

Use the [official CLI](https://github.com/googlecolab/google-colab-cli) in the existing WSL setup or an equivalent notebook. [GPU availability and limits vary](https://research.google.com/colaboratory/faq.html). Use a named session. A first paid pilot should stop after 20 optimizer steps or 15 minutes, whichever comes first. Measure compute units per hour from account changes during an isolated run. Estimate duration using measured steps per second with a separate allowance for evaluation, upload and export. Never assume a fixed units-per-hour rate.

The following is a **future runbook**. Implement `training/pilot.py` and its validated data bundle before running these commands. The driver must fail closed without its approved data manifest, hardware check, time limit and destination for checkpoint export.

```bash
# From WSL, after validating the local bundle and CLI help
colab --auth=oauth2 sessions
colab --auth=oauth2 new -s desktop-sft-pilot --gpu A100
# In the named session, stage only the reviewed bundle and locked dependencies
colab --auth=oauth2 status -s desktop-sft-pilot
colab --auth=oauth2 exec -s desktop-sft-pilot -f training/pilot.py
# Retrieve and verify all artifacts before releasing the VM
colab --auth=oauth2 stop -s desktop-sft-pilot
colab --auth=oauth2 sessions
```

Wrap creation and use in host-side `try/finally` with explicit teardown of the newly allocated session even after failure. Persist periodic adapter, optimizer, scheduler, RNG, cursor and metrics checkpoints to an approved durable destination. Verify a resume on a different runtime before a full run. Do not rely on the VM disk for the only copy. Stop after the pilot to review the projected cost. Scale only the winning arm.

## Export and local parity

1. Reload the exact original base in full precision suitable for merge. Attach the saved adapter and [merge with PEFT where supported](https://huggingface.co/docs/peft/en/developer_guides/checkpoint). Save processor, template and special tokens. Compare logits and greedy outputs against the unmerged adapter on fixed examples. Distinguish QLoRA base precision changes from merge errors.
2. Pin a llama.cpp revision with the architecture and vision converter tested. Use [the converter](https://github.com/ggml-org/llama.cpp/blob/master/convert_hf_to_gguf.py) for a high-precision text GGUF and matching [projector](https://github.com/ggml-org/llama.cpp/blob/master/tools/mtmd/README.md), then [quantize](https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md) once to Q4_K_M. Keep Q5 as a diagnostic. Regenerate the projector whenever its source weights change.
3. Compare the same 100 development prompts, including 30 images, at adapter, merged, high-precision GGUF and Q4 stages. Log disagreements, invalid actions and task-score deltas. Reject a Q4 drop above two percentage points or any new safety failure. Investigate templates, image transforms and grammar before retraining.
4. Ship the verified artifacts by digest, with model card, known failures and rollback pointer. Run the full [Windows evaluation](08-build-and-evaluate.md). A high score on the simulator does not qualify a model for live input.
