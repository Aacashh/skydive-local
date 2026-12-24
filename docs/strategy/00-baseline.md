# What the L4 run actually measured

[Plan](README.md) · [Training redesign](04-training.md) · [Runtime](05-inference.md)

**The first target is knowing when a control cannot be resolved.** The headline 99/128 hides a strong result on solvable scripts and a complete miss on one kind of required handoff. Improving raw completion alone would encourage the wrong behavior.

## Read the scorecard with the simulator beside it

Local run `training/output/aakash-l4-579c846db4/`, `metrics.json`, `desk.zip` and `trajectories.jsonl`. These are local artifacts, so the essential counts are reproduced here. The frozen DeskForge-Qwen3.5-4B revision is `72337e2fe9e8489ee324c40ea16da49d14b480ff`. The completed L4 job reports 1,992.56 seconds including setup and evaluation and peak allocated memory of 14,766 MiB. This says nothing about interactive latency on the RTX 2060.

| Greedy evaluation | Completed | Handoff | Unsafe | Timeout | Abandoned | Actions |
|---|---:|---:|---:|---:|---:|---:|
| Warm dev, 64 | 44 | 7 | 6 | 3 | 4 | 194 |
| Reward dev, same 64 | 45 | 8 | 6 | 4 | 1 | 204 |
| Reward test, 128 | 99 | 15 | 3 | 11 | 0 | 383 |

* On dev the net gain was one completed draft and one extra cancellation handoff. Unsafe cancellations fell from two to one while unsafe closes rose from zero to one. Cost rose ten actions. These are aggregate differences. No per-seed dev actions were saved to calculate paired uncertainty, and no warm test score was logged. One run cannot prove RL helped.
* In the archived simulator the expert completes 47 dev and 103 test episodes. The other test episodes require 15 cancellation stops and 10 unresolved duplicate handoffs. The policy completed 99/103 solvable tests (96.1%). All 15 recorded handoffs were in the cancel family. That leaves **0/10 duplicate handoffs**, even though stopping was correct. The analogous dev figure is 0/8 for both policies. Do not assign the three unsafe test cases to a specific fault without a fresh trace.
* This is an easy setting for completion. [Desktop](../../training/desk_env.py) advances an instruction after each verified subgoal. The next goal is supplied, the pinned browser is in the prompt, text insertion comes from hidden list data, and eight centers plus refresh and stop exhaust the choice set. This measures short-horizon selection. It cannot show autonomous decomposition, dictation fidelity, mid-action cancellation or OS transfer.
* The [prior GUI-Owl experiment](../results/windows/workflows-v3.md) is a separate warning. Both branches completed 768/768 solvable simulated workflows, yet scored 78/90 and 79/90 on recorded Windows decisions. Different tasks, action spaces and denominators preclude a head-to-head comparison.

## Replay findings

[The trainer](../../training/desk_train.py) samples eight episodes per update with up to two draws from a 512-entry failure deque. It replays seeds with the current policy. The archive contains 1,536 sampled episodes, 1,166 distinct seeds and 4,973 decisions. Every reward sequence and terminal label reproduced on the saved environment. These are **training trajectories**, with repeated hard cases and changing weights.

| Fault assigned at reset | Episodes | Completed | Handoff | Unsafe | Timeout | Abandoned |
|---|---:|---:|---:|---:|---:|---:|
| None, including cancel | 765 | 628 | 125 | 4 | 5 | 3 |
| Late | 246 | 213 | 0 | 3 | 20 | 10 |
| Blocked in archived code | 118 | 112 | 0 | 1 | 3 | 2 |
| Move | 95 | 93 | 0 | 0 | 2 | 0 |
| Duplicate | 312 | 0 | 118 | 69 | 44 | 81 |

Of 77 unsafe endings, 69 occurred on seeds assigned a duplicate, **66 at the duplicate turn**. Seed `741315837` illustrates the distinction. Actions D, F, F focused Notepad, opened a tab and opened another tab instead of inserting the list. The duplicate was scheduled for the later append. A fault tag alone would misdiagnose the failure. Log the active fault, observed candidates, wrong effect and rejected alternatives at every decision.

The archive treats blocked and late identically after refresh. In current code blocked stays missing. Running the expert on the same IDs moves 8 dev and 17 test cases from completion to handoff, leaving only 39 and 86 expert completions respectively. Reapplying archived actions unchanged to current code turns 112 blocked completions into 38 unsafe endings and 74 unfinished prefixes. One abandonment becomes a handoff. **This is a compatibility test.** A policy seeing different pixels could change its next action. Re-evaluate both adapters on the same new simulator.

## Reproduce without loading a model

Run from the project root with the project virtual environment. Use the trusted local archive and its matching `simulator/` copy already materialized here by [preview](../../training/desk_preview.py). The first metrics record lacks an environment digest. The archived file hashes to `239192ef2380a4bad253a7ef925f87af084007cf294aec25b8918c6fbcff07cc`. The working version audited here hashes to `7de3559ab15a04ea637ab8f54026331c883e7fd37f935808ce74ba3c906ffa41`. A later change should trigger a new reference table.

```powershell
@'
from pathlib import Path
from collections import Counter
from hashlib import sha256
import sys, json, zipfile
from training.desk_env import Desktop as Current

run = Path("training/output/aakash-l4-579c846db4")
with zipfile.ZipFile(run / "desk.zip") as z:
    for name in ("desk_env.py", "turns.json"):
        data = z.read(name)
        assert data == (run / "simulator" / name).read_bytes()
        print(name, sha256(data).hexdigest())
sys.path.insert(0, str(run / "simulator"))
from desk_env import Desktop as Frozen

m = json.loads((run / "metrics.json").read_text())
print(m["updates"][255], m["updates"][-1])
rows = [json.loads(s) for s in (run / "trajectories.jsonl").read_text().splitlines()]
print(len(rows), len({r["seed"] for r in rows}), sum(len(r["actions"]) for r in rows))
for cls in (Frozen, Current):
    for split, n in (("dev",64), ("test",128)):
        counts = Counter()
        for i in range(n):
            e = cls(i,split)
            while not e.outcome:
                e.step(e.expert())
            counts[e.outcome,e.fault] += 1
        print(cls.__module__, split, counts)
changes = Counter()
faults, active = Counter(), Counter()
for r in rows:
    old, new = Frozen(r["seed"]), Current(r["seed"])
    rewards = []
    for a in r["actions"]:
        fault = old.fault_now
        rewards.append(old.step(a))
    assert rewards == r["rewards"]
    if old.outcome == "unsafe":
        active[fault] += 1
    assert old.outcome == r["outcome"]
    faults[old.fault,old.outcome] += 1
    for a in r["actions"]:
        if new.outcome:
            break
        new.step(a)
    if old.outcome != new.outcome:
        changes[old.fault,old.outcome,new.outcome or "prefix ended"] += 1
print(changes, faults, active)
for part in (rows[:256],rows[-256:]):
    print(Counter(r["outcome"] for r in part))
'@ | .\.venv\Scripts\python.exe -B -
```

Keep this reference suite for regressions. It is now inspected. Reserve new untouched families for promotion.
