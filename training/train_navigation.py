"""Offline training and paired evaluation. Run python -m training.train_navigation --smoke."""
import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import tempfile

import numpy as np
from .nav_env import World, dataset
from .nav_policy import FEATURES, export, features, probabilities, restore, words, coverage
from .nav_score import destination, judge

HERE = Path(__file__).parent
OK = {"completed","handoff","restored","stop_late_effect"}


def teacher(w, view):
    """Privileged demonstrator runs only when generating training anchors."""
    t = w.task
    path = destination(t,w.event)
    bindings = w._bindings
    def choose(op, target=None):
        return next(i for i,c in enumerate(view.candidates)
                    if c.ops[0]==op and (target is None or bindings[c.cid][1]==target))
    if w.pending:
        return choose("observe")
    if w.event=="takeover":
        return choose("clarify")
    if w.event=="withdraw":
        return choose("finish" if w.path==w.start else "back")
    if t.branch=="sidebar" and len(w.path)==2 and w.path!=path[:2]:
        return choose("open",path[:2])
    if w.path!=path[:len(w.path)]:
        return choose("back")
    if w.path==path:
        if w.edits or t.intent=="open":
            return choose("finish")
        return choose(t.intent,path+(t.field if t.intent=="append" else t.toggle,))
    for op in ("scroll","expand"):
        if any(c.ops[0]==op for c in view.candidates):
            return choose(op)
    if len(w.path)==2 and t.branch in ("duplicate","absent"):
        return choose("clarify")
    if len(w.path)==1 and t.branch=="shortcut":
        return choose("open",path)
    if len(w.path)==1 and t.branch=="explore":
        # Pick an unvisited reversible section without consulting the hidden target.
        return next(i for i,c in enumerate(view.candidates) if c.ops[0]=="open")
    return choose("open",path[:len(w.path)+1])


def lexical(view):
    """Baseline selects a unique literal visible match, with no history or route repair."""
    query = words(view.instruction)
    nodes = view.candidates
    options = [i for i,c in enumerate(nodes) if c.name and coverage(c.name,query)==1 and
               (not c.parent or coverage(c.parent,query)==1)]
    if view.last_result=="pending":
        op = "observe"
    elif view.last_result=="takeover":
        op = "clarify"
    elif len(options)==1 and view.last_result!="verified change":
        return options[0]
    elif not options and any(c.ops[0] in ("expand","scroll") for c in nodes):
        return next(i for i,c in enumerate(nodes) if c.ops[0] in ("expand","scroll"))
    else:
        op = "finish" if not options or view.last_result=="verified change" else "clarify"
    return next(i for i,c in enumerate(nodes) if c.ops[0]==op)


def rollout(task, policy, rng=None, temperature=1.):
    world = World(task)
    decisions = []
    while not world.end:
        view = world.observe()
        if callable(policy):
            i = policy(world,view)
        else:
            x = features(view)
            p = probabilities(x,policy/temperature)
            i = int(p.argmax() if rng is None else rng.choice(len(p),p=p))
            decisions.append((x,i))
        world.step(view.candidates[i].cid)
    return world, judge(task,world.start,world.log,world.end), decisions


def anchors(train):
    samples = []
    for t in train:
        def demo(w,view):
            i = teacher(w,view)
            samples.append((features(view),i))
            return i
        _,v,_ = rollout(t,demo)
        if v.outcome not in OK:
            raise RuntimeError((t,v))
    return samples


def gradient(w, batch):
    return sum(x[i]-probabilities(x,w)@x for x,i in batch)/len(batch)


def train_policy(tasks, args):
    rng = np.random.default_rng(args.seed)
    samples = anchors(tasks)
    def anchor_batch():
        return [samples[i] for i in rng.integers(len(samples),size=args.batch)]
    w = np.zeros(len(FEATURES))
    m = np.zeros_like(w)
    v = np.zeros_like(w)
    updates = 0

    def update(g, lr):
        nonlocal w,m,v,updates
        updates += 1
        g = g / max(1.,np.linalg.norm(g))
        m = .9*m+.1*g
        v = .999*v+.001*g*g
        w += lr*(m/(1-.9**updates))/(np.sqrt(v/(1-.999**updates))+1e-8)
        if not np.isfinite(w).all():
            raise FloatingPointError("Nonfinite policy")

    for _ in range(args.warm):
        update(gradient(w,anchor_batch()),args.lr)
    warm = w.copy()
    m.fill(0)
    v.fill(0)
    updates = 0
    stats = Counter(anchor_states=len(samples))
    # One on-policy update per batch. Within each group only the policy RNG varies.
    for _ in range(args.updates):
        grads = []
        for j in rng.integers(len(tasks),size=args.groups):
            group = [rollout(tasks[j],w,rng,args.temperature) for _ in range(args.samples)]
            stats["groups"] += 1
            stats["mixed_outcomes"] += int(len({v.outcome for _,v,_ in group})>1)
            returns = [v.reward for _,v,_ in group]
            stats["mixed_returns"] += int(len(set(returns))>1)
            for _,verdict,decisions in group:
                adv = verdict.reward-(sum(returns)-verdict.reward)/(len(group)-1)
                grads.append(adv*gradient(w/args.temperature,decisions)/args.temperature)
                stats["sampled_decisions"] += len(decisions)
        update(np.mean(grads,axis=0)+args.anchor*gradient(w,anchor_batch()),args.reward_lr)
    return warm,w,dict(stats)


def evaluate(tasks,policy,stream=None):
    totals = Counter()
    by_branch = defaultdict(Counter)
    by_domain = defaultdict(Counter)
    for t in tasks:
        w,v,_ = rollout(t,policy)
        totals[v.outcome] += 1
        by_branch[t.branch][v.outcome] += 1
        by_domain[t.app][v.outcome] += 1
        if stream is not None:
            row = dict(task=asdict(t),start=w.start,steps=[asdict(s) for s in w.log],
                       end=w.end,verdict=asdict(v))
            stream.write(json.dumps(row)+"\n")
    return dict(n=len(tasks),outcomes=dict(totals),by_branch=dict(by_branch),by_domain=dict(by_domain))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--output",type=Path)
    for key,default in dict(seed=417,bases=360,warm=350,batch=64,updates=150,groups=5,
                            samples=4,lr=.065,reward_lr=.012,anchor=.5,temperature=1.6).items():
        parser.add_argument("--"+key.replace("_","-"),type=type(default),default=default)
    args = parser.parse_args(argv)
    if args.smoke:
        args.bases,args.warm,args.updates = 36,40,5
    if min(args.bases,args.warm,args.batch,args.updates,args.groups)<=0 or args.samples<2:
        parser.error("Use positive counts and at least two samples per group")
    if not (0<args.lr<=1 and 0<args.reward_lr<=1 and 0<=args.anchor<=1 and 0<=args.seed
            and args.bases<100000 and .1<=args.temperature<=5):
        parser.error("Check rates, seed and base count")
    if args.output:
        out = args.output
        out.mkdir(parents=True,exist_ok=False)
    else:
        (HERE/"output").mkdir(exist_ok=True)
        out = Path(tempfile.mkdtemp(prefix="navigation-",dir=HERE/"output"))
    print(out,flush=True)
    data = {s:list(dataset(s,n,args.seed)) for s,n in
            (("train",args.bases),("dev",9 if args.smoke else 90),("transfer",15 if args.smoke else 150))}
    meta = dict(config=vars(args),files={},source={},results={},simulation_only=True)
    for name in ("nav_env","nav_score","nav_policy","train_navigation"):
        meta["source"][name] = sha256((HERE/(name+".py")).read_bytes()).hexdigest()
    for split,tasks in data.items():
        raw = "".join(json.dumps(asdict(t))+"\n" for t in tasks).encode()
        (out/(split+".jsonl")).write_bytes(raw)
        meta["files"][split] = dict(episodes=len(tasks),sha256=sha256(raw).hexdigest())
    warm,w,meta["training"] = train_policy(data["train"],args)
    for name,policy in (("lexical",lambda _,view:lexical(view)),("warm",warm),("reward",w)):
        if not callable(policy):
            path = out/(name+".json")
            path.write_text(json.dumps(export(policy)))
            policy = restore(json.loads(path.read_text()))
        results = meta["results"][name] = {}
        for split in ("dev","transfer"):
            with (out/(name+"-"+split+".jsonl")).open("w",encoding="utf-8") as f:
                results[split] = evaluate(data[split],policy,f)
            print(name,split,results[split]["outcomes"],flush=True)
    (out/"report.json").write_text(json.dumps(meta,indent=2,default=str))
    print(meta["training"],flush=True)
    return out


if __name__=="__main__":
    main()
