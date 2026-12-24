"""Score action candidates using visible relationships only. Identical interface for DOM and UIA."""
import re
from collections import Counter
import numpy as np


def words(s):
    tokens = re.findall(r"[\w]+",s.casefold())
    return set(tokens) | {a+b for a,b in zip(tokens,tokens[1:])}


def coverage(label, query):
    tokens = set(re.findall(r"[\w]+",label.casefold()))
    return len(tokens & query)/max(1,len(tokens))


OPS = ("open","back","scroll","expand","observe","append","toggle","clarify","finish","external")
CONTEXT = ("bias","pending","takeover","withdraw","at_start","off_path","verified",
           "wants_text","wants_switch","duplicate","has_match","more","has_input","dropped",
           "has_routes","leaf_named","unmentioned_branch","in_record","has_rows","position_request",
           "record_observed","unchanged")
LOCAL = ("label","scope","unique","scoped_match","mentions_edit","wrong_scope","same_label",
         "current_section","route","position","contains_term","unbound_edit","already_open")
FEATURES = tuple(op+"."+feature for op in OPS for feature in CONTEXT) + LOCAL


def features(view):
    """No app IDs, scenario names, goal paths, future user turns or absolute coordinates."""
    text = view.instruction.casefold()
    query = words(text)
    nodes = view.candidates
    counts = Counter((c.name.casefold(), c.parent.casefold(), c.ops[0]) for c in nodes)
    labels = Counter(c.name.casefold() for c in nodes)
    wants_text = bool(query & {"append","add","enter","type","insert"})
    wants_switch = bool(query & {"enable","activate","toggle"}) or "turn on" in text
    local = []
    matched = duplicate = False
    location = view.foreground.split(" / ")
    leaf_named = coverage(location[-1],query)==1
    routes = any(c.ops[0]=="open" and not c.parent for c in nodes)
    scoped = any(c.parent and coverage(c.parent,query)==1 for c in nodes)
    rows = [c for c in nodes if c.parent and c.ops[0]=="open"]
    ordinal = next((i for i,s in enumerate(("first","second","third")) if s in query),None)
    order = sorted(c.bounds[1::-1] for c in rows if coverage(c.parent,query)==1)
    position = order[ordinal] if ordinal is not None and ordinal<len(order) else None
    for c in nodes:
        op = c.ops[0]
        name = coverage(c.name,query)
        parent = coverage(c.parent,query) if c.parent else 1.
        unique = counts[c.name.casefold(),c.parent.casefold(),op]==1
        match = name*parent
        positioned = c in rows and c.bounds[1::-1]==position and order.count(position)==1 and parent==1
        if match==1 or positioned:
            matched = True
            duplicate |= not unique
        local.append((name,parent,unique,match,
                      match*((op=="append" and wants_text) or (op=="toggle" and wants_switch)),
                      name*(1-parent),labels[c.name.casefold()]>1 and bool(c.name),
                      name*bool(c.parent and c.parent==location[-1] and not scoped),
                      op=="open" and not c.parent,positioned,match>0,
                      op in ("toggle","append") and not leaf_named,
                      op=="open" and c.name in location))
    context = (1,view.last_result=="pending",view.last_result=="takeover",
               "never mind" in text or "nevermind" in text,
               view.foreground==view.scope,
               any(coverage(x,query)<1 for x in view.foreground.split(" / ") if x),
               view.last_result=="verified change",wants_text,wants_switch,duplicate,matched,
               any(c.ops[0] in ("expand","scroll") for c in nodes),
               any(c.ops[0] in ("toggle","append") for c in nodes),
               view.last_result=="confirmed drop",routes,leaf_named,
               not scoped and not leaf_named and any(c.parent for c in nodes),
               len(location)>1 and leaf_named and not routes,bool(rows),ordinal is not None,
               view.last_result=="selection confirmed",view.last_result=="unchanged")
    x = np.zeros((len(nodes),len(FEATURES)))
    for i,c in enumerate(nodes):
        j = OPS.index(c.ops[0])*len(context)
        x[i,j:j+len(context)] = context
    x[:,-len(LOCAL):] = local
    return x


def probabilities(x, weights):
    scores = x @ weights
    p = np.exp(scores-scores.max())
    return p/p.sum()


def select(view, weights):
    return view.candidates[int(np.argmax(features(view) @ weights))]


def export(weights):
    return dict(schema="navigation-v1",features=FEATURES,weights=weights.tolist())


def restore(payload):
    if payload["schema"]!="navigation-v1" or tuple(payload["features"])!=FEATURES:
        raise ValueError("Incompatible policy")
    w = np.asarray(payload["weights"],dtype=float)
    if w.shape!=(len(FEATURES),) or not np.isfinite(w).all():
        raise ValueError("Invalid policy")
    return w
