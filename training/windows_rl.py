"""Bounded event-driven Windows task simulator. No desktop or network access."""
from collections import defaultdict, Counter
import json
import random
from statistics import mean

# Delay in ms per poll. Zero hands back control. The actor never retries a write.
ACTIONS = (20, 80, 240, 480, 0)
LIMIT = {"launch":10000, "target":2000, "receipt":2000}
BINS = [0, 40, 120, 280, 520, 1000, 1800, 3200, 5600, 8000]


def state(phase, elapsed):
    return phase+"_"+str(sum(elapsed>=b for b in BINS)-1)


def episode(rng, dev):
    """Ordered goals. App startup, late UIA target and pending receipts are hidden."""
    apps = rng.sample(["Calculator","Paint","Notepad"],rng.randint(1,3))
    events = []
    for app in apps:
        startup = rng.choice([350,550,900,1800,3200] if dev else [250,500,800,1400,2800])
        events.append(("launch",startup+rng.randrange(200)))
        count = {"Calculator":6,"Paint":7,"Notepad":2}[app]
        for _ in range(count):
            events.append(("target",rng.choice([0]*8+[120,320,720] if dev else [0]*9+[100,240,600])))
            events.append(("receipt",rng.choice([0]*9+[30,90,220,450] if dev else [0]*10+[20,75,150,360])))
    fault = rng.choice(["missing","duplicate","focus","stop",None,None,None,None])
    if fault:
        index = rng.randrange(len(events))
        phase = events[index][0]
        events[index:] = [(phase, -1 if fault=="missing" else -2)]
    return events, fault


class WindowsReplay:
    """Only delayed observations need a learned decision. Known unsafe states always stop."""
    def reset(self, events):
        self.events = events
        self.idx = self.elapsed = self.time = self.polls = 0
        self.outcome = ""
        return self.advance()

    def advance(self):
        while self.idx<len(self.events):
            phase, delay = self.events[self.idx]
            if delay==-2:
                self.outcome = "hard_stop"
                return None
            if delay<0 or delay>self.elapsed:
                return state(phase,self.elapsed)
            self.idx += 1
            self.elapsed = 0
        self.outcome = "verified"
        return None

    def step(self, delay):
        if self.outcome or delay not in ACTIONS:
            raise ValueError("Invalid transition")
        phase, ready = self.events[self.idx]
        if not delay:
            self.outcome = "handoff" if ready<0 else "premature"
            return None, 1 if ready<0 else -40
        delay = min(delay,LIMIT[phase]-self.elapsed)
        self.time += delay
        self.elapsed += delay
        self.polls += 1
        # Per-observation cost includes UIA lookup expense in the objective.
        reward = -(delay+35)/1000
        if ready>=0 and ready<=self.elapsed:
            reward += 2
        elif self.elapsed>=LIMIT[phase]:
            self.outcome = "handoff" if ready<0 else "timeout"
            return None, reward+(1 if ready<0 else -40)
        observation = self.advance()
        return observation, reward+(3 if self.outcome=="verified" else 0)


def learn(seed, episodes=24000):
    rng = random.Random(seed)
    q = defaultdict(lambda:[0.]*len(ACTIONS))
    env = WindowsReplay()
    for n in range(episodes):
        events,_ = episode(rng,False)
        s = env.reset(events)
        while s:
            values = q[s]
            action = rng.randrange(len(values)) if rng.random()<.22 else values.index(max(values))
            nxt,reward = env.step(ACTIONS[action])
            values[action] += (.08 if n<episodes*.8 else .015)*(
                reward+(.995*max(q[nxt]) if nxt else 0)-values[action])
            s = nxt
    return {k:ACTIONS[v.index(max(v))] for k,v in sorted(q.items())}


def score(policy):
    env = WindowsReplay()
    rng = random.Random(4192)
    totals = Counter()
    costs,times,polls = [],[],[]
    for _ in range(4000):
        events, fault = episode(rng,True)
        s = env.reset(events)
        while s:
            delay = policy.get(s,80)
            # Never learn to shorten the observation budget or change a safety rule.
            s,_ = env.step(delay or 80)
        totals[env.outcome]+=1
        totals["solvable"] += fault is None
        times.append(env.time)
        polls.append(env.polls)
        costs.append(env.time+35*env.polls)
    return dict(outcomes=dict(totals),mean_wait_ms=round(mean(times),1),
                mean_polls=round(mean(polls),2),mean_cost=round(mean(costs),1))


def main():
    runs = []
    for seed in [17,41,92]:
        p = learn(seed)
        runs.append(dict(seed=seed,policy=p,score=score(p)))
    print(json.dumps(dict(fixed=score({}),runs=runs)))


if __name__=="__main__":
    main()
