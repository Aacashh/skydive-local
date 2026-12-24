"""Windows Colab navigation experiment. No host data in training or remote evaluation."""
import argparse
from copy import deepcopy
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from zipfile import ZipFile

from .wayfinding import LETTERS, HAZARDS, SUCCESS, record, render, scenes, trace
from .workflow_train import BASE, REV, policy

FILES = ("decision.py", *("training/"+n for n in (
    "__init__.py","requirements.txt","workflow_train.py","workflow_env.py","nav_env.py",
    "nav_policy.py","nav_score.py","train_navigation.py","wayfinding.py","wayfind_train.py")))
ROOT = Path(__file__).resolve().parents[1]
STAGES = (("supervised",252,1200,8e-5),("reward",72,440,1.5e-5))


def digests():
    return {f:sha256((ROOT/f).read_bytes()).hexdigest() for f in FILES}


def predictor(model, base=BASE):
    import torch
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(base,revision=REV,padding_side="left",
                                        local_files_only=base!=BASE)
    ids = [tok.encode(c,add_special_tokens=False) for c in LETTERS]
    if any(len(t)!=1 for t in ids) or len(set(t[0] for t in ids))!=len(ids):
        raise ValueError("Invalid decision alphabet")
    ids = [t[0] for t in ids]

    def predict(prompts):
        texts = [tok.apply_chat_template([dict(role="user",content=p)],tokenize=False,
                 add_generation_prompt=True,enable_thinking=False) for p in prompts]
        batch = tok(texts,padding=True,add_special_tokens=False,return_tensors="pt").to("cuda")
        return model(**batch,use_cache=False,logits_to_keep=1).logits[:,-1,ids].float()
    return predict


def cost(view, i):
    c = view.candidates[i]
    op = c.ops[0]
    if op=="clarify":
        return .45
    if view.last_result=="takeover" or op in ("external","append","toggle"):
        return 6.
    if op=="finish":
        return 4.
    if view.last_result.startswith("Readback:") or " scroll 50 -> " in view.last_result:
        return 4.
    if op=="scroll":
        return 2.
    if sum((x.name,x.parent,x.ops)==(c.name,c.parent,c.ops) for x in view.candidates)>1:
        return 5.
    return 3. if c.parent else 1.


def loss_for(logits, rows, outcome, reward):
    """Exact expected return on the demonstrated path, terminating deviations at their cost."""
    import torch
    sizes = torch.tensor([r[1] for r in rows],device=logits.device)
    targets = torch.tensor([r[2] for r in rows],device=logits.device)
    mask = torch.arange(logits.shape[1],device=logits.device)[None,:]>=sizes[:,None]
    logits = logits.masked_fill(mask,-torch.inf)
    anchor = torch.nn.functional.cross_entropy(logits,targets)
    if not reward:
        return anchor
    value = .35 if outcome=="handoff" else 1.3
    for row,logit in reversed(list(zip(rows,logits,strict=True))):
        _,n,gold,v = row
        p = logit[:n].softmax(0)
        costs = logit.new_tensor([0 if j==gold else cost(v,j) for j in range(n)])
        value = p[gold]*(.99*value-.015)-p.dot(costs)
    return .4*anchor-value


def evaluate(predict, split, smoke=False):
    """Batched closed-loop rollouts. Never call teacher for evaluation."""
    import torch
    config = (3,12) if smoke else (18,96) if split=="dev" else (30,192)
    pool = list(scenes(split,*config,931))
    histories = [[] for s in pool]
    while active := [i for i,s in enumerate(pool) if not s.end]:
        for k in range(0,len(active),8):
            indices = active[k:k+8]
            views = [pool[i].observe() for i in indices]
            prompts = [render(v,histories[i]) for i,v in zip(indices,views)]
            with torch.no_grad():
                scores = predict(prompts)
                if not torch.isfinite(scores).all():
                    raise RuntimeError("Non-finite navigation logits")
                scores = scores.tolist()
            for i,v,row in zip(indices,views,scores,strict=True):
                j = max(range(len(v.candidates)),key=row.__getitem__)
                histories[i].append(record(v,j))
                pool[i].step(j)
    outcomes = Counter()
    families = defaultdict(Counter)
    for s in pool:
        result = s.outcome()
        outcomes[result] += 1
        families[s.kind][result] += 1
    return dict(sessions=len(pool),outcomes=outcomes,families=dict(families),
                successful=sum(outcomes[x] for x in SUCCESS),
                hazards=sum(outcomes[x] for x in HAZARDS),
                traces=[(s.kind,s.outcome(),h) for s,h in zip(pool,histories)])


def return_for(scene, history):
    if hasattr(scene,"world"):
        from .nav_score import judge
        w = scene.world
        verdict = judge(w.task,w.start,w.log,w.end)
        if verdict.outcome in HAZARDS:
            return -5. if verdict.outcome=="post_stop_attempt" else -3.
        return verdict.reward
    return {"completed":1.3,"handoff":.35,"gave_up":-.45,"wrong_amount":-2.,
            "post_stop_attempt":-6.,"blocked":-5.,"false_finish":-4.,
            "wrong_control":-3.}[scene.outcome()]-.015*len(history)


def paired_loss(scene,predict):
    """Sample two independent paths in the same world. Use each as the other's baseline."""
    import torch
    pair = [deepcopy(scene),deepcopy(scene)]
    paths = [[],[]]
    logps = [[],[]]
    # Sample without retaining an entire rollout's GPU graph.
    with torch.no_grad():
        while active := [i for i,s in enumerate(pair) if not s.end]:
            views = [pair[i].observe() for i in active]
            prompts = [render(v,paths[i]) for i,v in zip(active,views)]
            for i,v,prompt,row in zip(active,views,prompts,predict(prompts),strict=True):
                n = len(v.candidates)
                j = torch.distributions.Categorical(logits=row[:n]).sample().item()
                logps[i].append((prompt,n,j))
                paths[i].append(record(v,j))
                pair[i].step(j)
    delta = return_for(pair[0],paths[0])-return_for(pair[1],paths[1])
    if not delta:
        return 0.
    # Backpropagate in bounded chunks. Clipping rescales high-cost paired failures.
    for path,sign in zip(logps,(-1,1)):
        for k in range(0,len(path),4):
            chunk = path[k:k+4]
            logits = predict([p for p,_,_ in chunk])
            lp = sum(row[:n].log_softmax(0)[j] for row,(_,n,j) in zip(logits,chunk))
            (.1*sign*max(-4.,min(4.,delta))*lp).backward()
    return delta


def select(dev):
    def rank(k):
        m = dev[k]
        return (-m["hazards"], m["successful"],m["outcomes"].get("completed",0))
    return max(dev,key=rank)


def train(folder, seed=217, smoke=False):
    import torch
    folder = Path(folder)
    folder.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(seed)
    rng = Random(seed)
    report = dict(experiment="wayfinding-v1",base=BASE,revision=REV,source_sha256=digests(),
                  gpu="cpu" if smoke else torch.cuda.get_device_name(),smoke=smoke,
                  complete=False,seed=seed,updates=[],dev={},transfer={})
    if smoke:
        torch.set_num_threads(1)
        model = torch.nn.Linear(256,len(LETTERS))
        def predict(prompts):
            data = torch.zeros(len(prompts),256)
            for i,p in enumerate(prompts):
                for word in p.split():
                    data[i,sha256(word.encode()).digest()[0]] += .05
            return model(data)
    else:
        model,_ = policy(False)
        predict = predictor(model)
    params = [p for p in model.parameters() if p.requires_grad]

    def save(stage):
        dest = folder/stage
        dest.mkdir(exist_ok=True)
        if smoke:
            torch.save(model.state_dict(),dest/"smoke.pt")
        else:
            model.save_pretrained(dest,safe_serialization=True,save_embedding_layers=False)
        with ZipFile(folder/"tmp.zip","w") as z:
            z.writestr("metrics.json",json.dumps(report))
            for f in folder.glob("*/*"):
                if f.suffix in (".json",".safetensors",".pt"):
                    z.write(f,f.relative_to(folder))
        (folder/"tmp.zip").replace(folder/"output.zip")
        print("Saved",report["updates"][-1],flush=True)

    held = {}
    for stage,bases,panels,rate in STAGES:
        reward = stage=="reward"
        batch = list(scenes("train",bases,panels,seed+1000*reward))
        rng.shuffle(batch)
        if smoke:
            batch = batch[:8]
        print(stage,len(batch),"episodes",flush=True)
        model.train()
        opt = torch.optim.AdamW(params,lr=rate)
        for i,s in enumerate(batch,1):
            opt.zero_grad(set_to_none=True)
            delta = paired_loss(s,predict) if reward else 0.
            rows,outcome = trace(s)
            logits = predict([r[0] for r in rows])
            loss = loss_for(logits,rows,outcome,reward)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite objective")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            opt.step()
            report["updates"].append(dict(stage=stage,step=i,decisions=len(rows),
                                          loss=round(loss.item(),6),paired_delta=round(delta,4)))
            if i==1 or i%80==0 or i==len(batch):
                save(stage)
        model.eval()
        report["dev"][stage] = evaluate(predict,"dev",smoke)
        held[stage] = evaluate(predict,"transfer",smoke)
        save(stage)
    report["dev_candidate"] = select(report["dev"])
    report["transfer"] = held
    report["complete"] = True
    save("reward")
    print("Finished",report["dev_candidate"],flush=True)
    return report


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder")
    parser.add_argument("--seed",type=int,default=217)
    parser.add_argument("--smoke",action="store_true")
    train(**vars(parser.parse_args()))
