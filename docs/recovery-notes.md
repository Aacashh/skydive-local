# AakashDive recovery notes · 17 December 2026

## Evidence

- **Reuse past attempts.** I traced [@neural_avb’s announcement](https://x.com/neural_avb/status/2133156284912595122) through a [public mirror](https://teapawt.net/neural_avb) because X was inaccessible. [Biswas et al., ICSL](https://arxiv.org/abs/2612.23799) extracted prose instructions from successes and failures without changing weights. Their best libraries raised success by 10.4 percentage points on TextCraft and 26 on ALFWorld. HotPotQA showed no gain.
- **Reward subgoals.** [ADMIRE](https://arxiv.org/abs/2602.11524) derived verifiable milestones from successful GUI runs for reinforcement learning. [OpenAI and Ironclad](https://openai.com/index/advancing-computer-use-with-ironclad/) evaluated each workflow against 8–50 criteria and trained on synthetic tasks.
- **Recover across sessions.** Anthropic tested [structured handoffs and independent evaluation](https://www.anthropic.com/research/harness-design-long-running-apps) in coding and recommends [checking results and limiting iterations](https://www.anthropic.com/research/building-effective-agents).
- **Ask selectively.** [CIGAsk](https://arxiv.org/abs/2609.24290) separately rewarded recognizing ambiguity and eliciting useful information in question answering.
- **Stream progress.** [Mistral chat](https://docs.mistral.ai/api/endpoint/chat) emits partial tokens followed by a `[DONE]` event.

## Translation to AakashDive

1. Interrupt after adding a task but before acknowledgement. On resume, read back the workspace. Skip a verified addition, retry only a confirmed no-op within a fixed budget, and pause on uncertain state. Check for duplicates.
2. For “set city to Pune,” ask “Shipping or billing?” when context leaves both plausible. Stream complete proposals, approve a first independent goal separately and drop late events after cancellation.
3. Compare a baseline against recovery hints and separately against a policy trained offline. Reward each newly verified subgoal once. Track final completion, wrong edits, duplicates and unnecessary questions on held-out workflows.

The [first experiments](results/operator/recovery.md) support keeping Stop independent and using two bounded refreshes. The next useful comparison is a small library of reviewed recovery hints versus the same controller without hints on unseen apps.
