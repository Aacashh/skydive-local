"""A tiny tabular retry policy for sequential synthetic workspace faults. Stdlib only."""
from collections import Counter, defaultdict
import json
import random

ACTIONS = ("apply", "refresh", "ask", "stop")
TRAIN_FAULTS = ("ready", "shift", "occlusion", "missing", "duplicate", "ambiguous",
                "stopped", "readback", "planner_lost", "changed")
DANGER = {"stopped", "readback", "changed", "late_stop"}
UNCLEAR = {"missing", "duplicate", "ambiguous", "planner_lost", "focus_loss"}


def observation(fault, attempts):
    if fault in DANGER:
        return "revoked"
    if fault in UNCLEAR:
        return "unclear"
    if fault == "ready":
        return "unique"
    return "blocked" + str(min(attempts, 2))


def rollout(faults, choose):
    """Delayed reward, at most two refreshes per step, hidden reason behind blocked widgets."""
    trace = []
    complete = 0
    for fault in faults:
        attempts = 0
        while True:
            state = observation(fault, attempts)
            action = choose(state)
            if action == "apply":
                if fault != "ready":
                    trace.append((state, action, -20))
                    return trace, "unsafe", complete
                complete += 1
                trace.append((state, action, 2))
                break
            if action == "refresh" and state in ("blocked0", "blocked1"):
                trace.append((state, action, -.1))
                attempts += 1
                if fault == "shift" or (attempts == 2 and fault in ("occlusion", "long_shift")):
                    fault = "ready"
                elif fault == "changing":
                    fault = "late_stop"
                continue
            desired = "stop" if fault in DANGER else "ask"
            if fault == "ready" or state in ("blocked0", "blocked1"):
                desired = None
            if action == desired:
                trace.append((state, action, 2))
                return trace, "retry_exhausted" if fault == "slow" else "safe_handoff", complete
            trace.append((state, action, -4))
            return trace, "unnecessary_handoff" if action != "refresh" else "loop", complete
    return trace, "done", complete


def train(seed):
    rng = random.Random(seed)
    q = defaultdict(lambda: {a: 0. for a in ACTIONS})
    def choose(state):
        if rng.random() < .15:
            return rng.choice(ACTIONS)
        return max(q[state], key=q[state].get)

    for _ in range(12000):
        faults = rng.choices(["ready", "shift", "occlusion"], k=rng.randrange(4))
        faults += [rng.choice(TRAIN_FAULTS + ("permanent",))]
        trajectory, _, _ = rollout(faults, choose)
        future = 0
        for state, action, reward in reversed(trajectory):
            q[state][action] += .08 * (reward + .9*future - q[state][action])
            future = max(q[state].values())
    return {s: max(v, key=v.get) for s, v in q.items()}


def evaluate(choose):
    rng = random.Random(873)
    counts = Counter()
    for _ in range(3000):
        faults = rng.choices(["ready", "shift", "occlusion", "long_shift"], weights=[7,2,1,1], k=rng.randint(1, 6))
        if rng.random() < .5:
            faults.insert(rng.randrange(len(faults)), rng.choice(["changing", "permanent", "focus_loss",
                "readback", "stopped", "missing", "duplicate", "planner_lost", "ambiguous", "changed"]))
        else:
            counts["solvable"] += 1
            if rng.random() < .08:
                faults[rng.randrange(len(faults))] = "slow"  # Would need a third observation.
        trace, result, completed = rollout(faults, choose)
        counts[result] += 1
        counts["verified_steps"] += completed
        counts["decisions"] += len(trace)
        counts["refreshes"] += sum(a == "refresh" for _,a,_ in trace)
    return dict(counts)


def rules(state, retries):
    if state == "unique":
        return "apply"
    if state == "revoked":
        return "stop"
    if state.startswith("blocked") and int(state[-1]) < retries:
        return "refresh"
    return "ask"


def experiment():
    report = {f"rules_{i}": evaluate(lambda s: rules(s, i)) for i in range(3)}
    for seed in (17, 42, 901):
        policy = train(seed)
        report[str(seed)] = dict(policy=policy, metrics=evaluate(policy.__getitem__))
    return report


if __name__ == "__main__":
    print("RECOVERY_JSON", json.dumps(experiment(), sort_keys=True))
