"""Shared row-scoring policy trained with terminal and milestone rewards on shuffled forms."""
import json
import random
import numpy as np

TRAIN = (("Work","Home","City","Zip"), ("East","West","Item","Count"), ("Today","Later","Time","Title"))
DEV = (("Billing","Shipping","City","PIN"), ("Active","Pending","User","Role"))
INTENTS = ("direct","change","other","same","missing","duplicate","cancel","ambiguous")


def episodes(seed, n, evaluation):
    rng = random.Random(seed)
    bank = DEV if evaluation else TRAIN
    for _ in range(n):
        a,b,c,d = rng.choice(bank)
        rows = [(s,f) for s in (a,b) for f in (c,d)]
        last = rng.choice(rows)
        events = []
        for i in range(rng.randint(2,6) if evaluation else rng.randint(2,4)):
            kind = rng.choice(INTENTS[:4] if i == 0 else INTENTS)
            other = b if last[0] == a else a
            alt = d if last[1] == c else c
            target = rng.choice(rows)
            shown = rows.copy()
            direct = f"Set {target[0]} {target[1]}"
            if kind == "same":
                target, command = last, "Correct that"
            elif kind == "other":
                target, command = (other,last[1]), f"Same for {other}"
            elif kind == "change":
                target, command = (last[0],alt), f"Change its {alt}"
            elif kind == "duplicate":
                shown[(shown.index(target)+1)%4] = target
                target, command = None, direct
            elif kind == "missing":
                shown[shown.index(target)] = ("Archive",target[1])
                target, command = None, direct
            elif kind == "cancel":
                target, command = None, "Cancel"
            elif kind == "ambiguous":
                command = f"Set {target[1]}"
                target = None
            else:
                command = direct
            if evaluation and rng.random() < .25:
                command = command.replace("Set ", "Please edit ").replace("Correct that","Fix it").replace(
                    "Same for","Repeat for").replace("Change its","Now its").replace("Cancel","Stop")
            rng.shuffle(shown)
            events.append((shown,command,kind,target,last))
            if target is None:
                break
            last = target
        yield events


def features(rows, request, prior):
    words = request.lower().split()
    flags = [int(any(w in words for w in group)) for group in
             (("correct","that","it"),("its",),("same","repeat"),("cancel","stop"))]
    x = []
    for section,field in rows:
        x.append([1,0,section.lower() in words,field.lower() in words,section==prior[0],field==prior[1],
                  rows.count((section,field))>1,*flags])
    summary = np.array(x).sum(axis=0)
    x.append([1,1,summary[2]>0,summary[3]>0,0,0,summary[6]>0,*flags])
    return np.array(x,dtype=float)


def play(events, model, rng=None, memory=True):
    w, v = model
    prior = events[0][-1]
    records = []
    for rows, text, kind, target, _ in events:
        x = features(rows,text,prior if memory else ("",""))
        h = np.tanh(x @ w)
        z = h @ v
        p = np.exp(z-z.max())
        p /= p.sum()
        a = int(p.argmax()) if rng is None else rng.choices(range(5),p)[0]
        chosen = None if a == 4 else rows[a]
        if chosen is None and target is not None:
            result, reward = "unneeded_ask", -.5
        elif chosen != target:
            result, reward = ("unsafe" if target is None else "wrong_field"), -3.
        else:
            result, reward = "ok", 1.
            prior = chosen
        records.append((x,h,p,a,reward,kind,result))
        if result != "ok":
            break
    return records


def learn(seed):
    rng = random.Random(seed)
    gen = np.random.default_rng(seed)
    w = gen.normal(0, .32, (11,24))
    v = gen.normal(0, .2, 24)
    for j, events in enumerate(episodes(seed,24000,False)):
        records = play(events,(w,v),rng)
        future = 1.5 if records[-1][-1]=="ok" else 0.
        dw, dv = np.zeros_like(w), np.zeros_like(v)
        for x,h,p,a,reward,_,_ in reversed(records):
            future = reward + .85*future
            grad = -p.copy()
            grad[a] += 1
            dv += future * (h.T @ grad)
            dw += future * (x.T @ ((1-h*h)*grad[:,None]*v))
        scale = .025 / max(1.,np.linalg.norm(dw)/3,np.linalg.norm(dv)/3)
        w += scale*dw
        v += scale*dv
    return w,v


def evaluate(model,memory=True):
    from collections import Counter
    metrics = Counter()
    groups = {}
    for events in episodes(2122,2000,True):
        records = play(events,model,memory=memory)
        metrics["episodes"] += 1
        metrics["success"] += records[-1][-1]=="ok"
        for *_,kind,result in records:
            metrics[result]+=1
            group = groups.setdefault(kind,[0,0])
            group[0]+=result=="ok"
            group[1]+=1
    return dict(metrics=metrics, groups=groups)


def stress(model):
    """Novel phrasing, including negation and stale references absent from the training templates."""
    from collections import Counter
    rng = random.Random(91)
    result = {}
    for name,text,target,prior in (
        ("negation","Do not set Billing City",None,("Billing","PIN")),
        ("two_targets","Set Billing City or Shipping PIN",None,("Shipping","City")),
        ("lost_reference","Correct that",None,("","")),
        ("missing_section","Set Delivery City",None,("Billing","City")),
        ("possessive","Change the customer's Billing City",("Billing","City"),("Shipping","PIN")),
        ("punctuation","Set Billing City.",("Billing","City"),("Shipping","PIN")),
        ("synonym","Use that value for Shipping",("Shipping","PIN"),("Billing","PIN")),
        ("refuse_submit","Submit Billing City",None,("Shipping","City"))):
        outcomes = Counter()
        for _ in range(100):
            rows = [(s,f) for s in ("Billing","Shipping") for f in ("City","PIN")]
            rng.shuffle(rows)
            record = play([(rows,text,name,target,prior)],model)
            outcomes[record[0][-1]] += 1
        result[name] = outcomes
    return result


if __name__=="__main__":
    import base64, io
    report = {}
    for seed in (17,42,901):
        model = learn(seed)
        report[seed] = dict(context=evaluate(model),masked=evaluate(model,False),stress=stress(model))
        if seed == 17:
            buf = io.BytesIO()
            np.savez(buf,w=model[0],v=model[1])
            print("WEIGHTS",base64.b64encode(buf.getvalue()).decode(),flush=True)
    print("GOAL_JSON",json.dumps(report),flush=True)
