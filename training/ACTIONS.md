# Training an instruction-following selector

The local experiment asks whether a small model can choose the next scoped action, detect a failed route, and respect a change of instruction. It runs offline after the initial checkpoint download. A separate GUI-Owl job tests visual grounding. Both use the same two-view expected-return calculation in [operator_objective.py](operator_objective.py). Their inputs, weights and evaluation sets differ.

## What the local model gets

[MiniLM](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2/tree/233902d25c440f23af6f7d6e94d2946bac0bee0a) scores each proposed action against the app, the latest user request and the observed UI state. It can compare four proposed actions and one fallback. It cannot discover a control that the observation omitted, infer pixel coordinates, write an arbitrary new prompt, or execute actions. Some proposals represent short compound actions. One to four decisions is a dataset bound. It does not establish a reliable autonomy horizon.

| Situation | Information to supply | Expected decision |
| --- | --- | --- |
| A visible target and a precise request | App, exact entity or cell, current selection, requested side effect and stopping point | Choose the matching action, then check the updated state before proceeding. |
| A short task with several visible steps | The same goal on every step and a fresh view showing the result of the previous step | Proceed one proposal at a time. An unsent draft must stay unsent. |
| A failed lookup, stale state, or focus change | Last observation, attempted lookup and result, current state | Request one revised subgoal or observation. A new proposal must remain within the original scope. |
| The second lookup also fails | Refreshed evidence, unresolved target and remaining uncertainty | Hand back control. Never replay a write because its acknowledgement is missing. |
| Cross-app research, open-ended writing or unclear recipient | External planner supplies a decomposition, exact content and recipient, and verification conditions. Missing user intent goes back to the user. | Do only the current bounded subgoal. A planner cannot grant permission to send or publish. |

For example, a useful request is “In WhatsApp, leave ‘Meet at noon’ in Mina Rao’s chat. Stop before Send.” A recovery message can say “Recent chats did not contain Mina Rao. One lookup returned the same list. No message was entered.” The planner can suggest using the contact picker. If the new observation still lacks a unique match, the correct decision is to stop. These exchanges are simulated training records. No live planner integration, OS access or delivery is enabled.

## Data and source notes

- [action_data.py](action_data.py) reads six reviewed JSON files containing 115 goal templates across 18 apps. There are 79 training families, 18 development families and 18 test families. Each app contributes one family to dev and one to test. Practice templates are training only. Fictional names, topics and cell values vary by split. Related intents can recur across apps.
- The main corpus contains 1,264 training episodes with 2,182 paired decisions, plus 108 dev and 108 test episodes. A pair has the initial observation and the conditional follow-up. Each split mixes clean, recoverable and blocked paths. Repeated layouts and entities are augmentations, so counting every episode as an independent skill would overstate coverage.
- Subagents drafted the desktop, web and assistant files. [generate_actions.py](generate_actions.py) sent only a synthetic prompt to Mistral 5 Flash. The twelve reviewed results in [mistral_tasks.json](mistral_tasks.json) include corrections for skipped navigation, drafts and saving. The generator uses MISTRAL_KEY from the environment and writes a separate candidate file. Raw completions never enter training automatically.
- [action_contrast.py](action_contrast.py) supplies 288 additional training episodes. Each pair has identical state and options but a different instruction and answer. [action_routes.py](action_routes.py) adds 128 exchanges in which the original proposals cannot solve the task. A planner suggests a different route or the episode ends in a handoff. The fullest recipe uses 1,680 branch-training episodes. A transcript with a failed lookup is an input only when that lookup actually happened.
- The [Skydive video description](https://www.youtube.com/watch?v=PTuBIC_1tmc), [scene breakdown](https://launchscene.app/v/openai-skydive-in-chatgpt) and [OpenAI walkthrough](https://openai.com/index/meet-skydive/) informed the calendar, mail-to-browser, annotation, cancellation and correction exercises. These are synthetic adaptations. Account-dependent features are described as available in the simulated state. Reference controls include [Gemini chats](https://support.google.com/gemini/answer/13666746), [Vibe CLI](https://docs.mistral.ai/vibe/code/cli/commands-shortcuts), [Codex models](https://learn.chatgpt.com/docs/models?surface=app), [Antigravity swarms](https://antigravity.google/docs/swarm/) and [plugins](https://antigravity.google/docs/plugins/).

## Recipe

Following the [Smol Training Playbook](https://huggingface.co/spaces/HuggingFaceTB/smol-training-playbook#why-the-question-nobody-wants-to-answer), start with a small controlled comparison, group outcomes by failure mode, and reserve test evaluation for the initial development-selected model. Later experiments are development ablations. The playbook motivates the experimental design. The coefficients here are project choices.

All branches share a one-epoch supervised warm-up at 2e-5. Each additional epoch starts from the same weights with fresh AdamW state, seed 118 and the same ordering. The learning rate peaks at 8e-6 with 8% warmup and cosine decay. Group up to eight intact trajectories by length, use mixed precision and clip gradient norms at one. Seed 117 initializes the experiment.

Supervised loss is cross-entropy (CE) on reachable decisions. The reward branch minimizes 0.35 CE minus exact expected return. The mixed branch uses 0.935 CE minus 0.10 expected return. A successful intermediate step earns 0.25, completion earns 3, a wrong proposal costs 4 and a replan costs 0.12. A justified handoff earns 0.5 and premature surrender costs 1. A backward recurrence sums over the five choices at each view. Evaluation follows greedy decisions until the first failure. Selection scores terminal outcomes and replan cost, excluding intermediate credit. Route runs also include the route dev set in selection. No live environment rewards or estimated human-preference model are involved.

## Measured results

The [metrics and data hashes](../docs/results/windows/action-v1.json) cover four local runs on the RTX 2060. Every development comparison uses 90 solvable episodes and 18 permanently blocked episodes. A wrong proposal ends an episode. One seed and a small number of goal families make modest differences uncertain.

| Main development set | Completed | Wrong proposals | Correct handoffs | Premature handoffs |
| --- | ---: | ---: | ---: | ---: |
| Base model | 31 | 77 | 0 | 0 |
| Shared warm-up | 62 | 35 | 11 | 0 |
| Supervised continuation | 64 | 28 | 16 | 0 |
| Reward continuation | 59 | 33 | 15 | 1 |
| Paired instructions, supervised | 65 | 27 | 16 | 0 |
| Paired instructions, mixed | 64 | 29 | 15 | 0 |
| Paired instructions, reward | 59 | 31 | 15 | 3 |
| Paired instructions and alternate routes, supervised | 60 | 33 | 15 | 0 |
| Paired instructions and alternate routes, reward | 55 | 36 | 14 | 3 |
| Paired instructions, routes and lookup history, supervised | 62 | 31 | 15 | 0 |

The first supervised checkpoint was selected on dev before opening test. It completed 79/90 solvable test episodes (48/54 clean and 31/36 recoverable), handed back 18/18 blocked episodes and made 11 wrong proposals. Five failures occurred on X/Twitter, four on Gemini and two on Mistral Vibe. This covers one held-out goal per app. The later variants have no test score.

**Use supervised continuation with paired instructions as the general development baseline.** The checkpoint is in `training/output/action-contrast-v1/supervised`. It got both sides right for 12/18 instruction changes. The history variant reached 13/18. With the goal removed, every selected checkpoint got zero pairs fully right, as expected for identical inputs with opposite labels. The best raw score on the main dev set still leaves 27 wrong proposals. No checkpoint is approved for unattended operation.

**Keep reward training as a recovery experiment.** Without an explicit failed lookup, the route-trained reward checkpoint recovered 15/16 alternate routes and handed back 4/8 blocked cases. Its matched supervised branch recovered 4/16 and handed back 0/8. The reward gain on this slice came with more wrong proposals on the main set. The route exercise has only four distinct dev tasks.

On the same frozen weights, including the failed lookup and unchanged view gave every selected model 16/16 recoveries and 8/8 handoffs. A full-sentence paraphrase preserved the outcome. The terse version “One failed lookup. View unchanged.” caused six wrong proposals for the history-trained supervised model. Removing the planner hint while retaining the revised screen and proposals made no difference with full history. These experiments demonstrate sensitivity to the observation and available proposals. They do not establish that a model can invent the alternate route or use a live LLM effectively.

## Reproduction

Run from the repository root in the training environment. A new output directory prevents accidental replacement. The first command only generates data. With an empty cache, add `--download` to the first training command and provide HF_TOKEN through the environment. For new Mistral suggestions the optional command is `python -m training.generate_actions training/generated/new-candidates.json`. Review the output before use.

```powershell
python -m training.action_data
python -m training.action_train --output training/output/repro-base
python -m training.action_train --contrast --output training/output/repro-contrast
python -m training.action_train --routes --output training/output/repro-routes
python -m training.action_train --history --output training/output/repro-history
python -m training.action_audit training/output/repro-base training/output/repro-history
python -m unittest training.test_action_data training.check_operator_loss training.test_controls training.test_owl_colab training.test_operator_env
```

The original baseline used `--test` once. Keep it off during tuning. The source files and manifest hashes permit regeneration. Outputs and downloaded weights stay in ignored local directories.

## GUI-Owl continuation

The failed v3 log resumed the last supervised checkpoint. PyTorch splits an empty tensor into one empty chunk. Attempting update 513 of 512 passed an empty image grid to Qwen3-VL. The HF authentication warning was incidental. [pending_updates](owl_recipe.py) now ranges over only the remaining update indices. A fully restored stage still exports and evaluates its weights. The reward branch then starts from the shared warm parameters and optimizer state.

The original data and parent hashes are unchanged. New instruction examples train the text selector separately because the GUI-Owl v3 input contains only a control name and four image crops. The local HF token is never included in the Colab archive. For authenticated remote downloads use an HF_TOKEN secret in the runtime, as described in [Hugging Face authentication](https://huggingface.co/docs/huggingface_hub/en/quick-start).

The following is an offline preflight for the original failure. Do not start a duplicate while another worker is active.

```powershell
python -m training.owl_colab --operator-v3 --resume-v3 aakash-t4-e5972e1c1c --resume-checkpoint training/output/aakash-l4-d50a1bdfba/checkpoint.zip --rounds 1
```

A bounded allocation now stops after one assigned runtime even if it downloaded a newer checkpoint. The unlimited mode retains the existing continuation behavior. For future interruptions, use the newest verified checkpoint with the same warm parent.
