"""Whole-task return for an ordered sequence of two-view decisions."""
import torch


def trajectory_loss(z,labels,*,rl=True):
    """Inputs are (tasks, steps, 2 views, 5 actions) and (tasks, steps, 2).

    Each choice is a terminal wrong proposal, a successful transition, or one read-only
    refresh. Dynamic programming integrates all actions without sampling a mouse event.
    """
    if z.ndim!=4 or z.shape[-2:]!=(2,5) or labels.shape!=z.shape[:-1]:
        raise ValueError("Each decision needs two views and five actions.")
    logp = z.float().log_softmax(-1)
    target = logp.gather(-1,labels.unsqueeze(-1)).squeeze(-1)
    available = labels!=4
    # A permanently blocked step makes all later stages unreachable, including for SFT.
    solvable = available[:,:,1].float()
    prefix = torch.cat([torch.ones_like(solvable[:,:1]),solvable[:,:-1]],1).cumprod(1)
    ce = -(prefix*target.mean(-1)).sum(1)/prefix.sum(1)
    if not rl:
        return ce
    abstain = logp[...,4].exp()
    right = target.exp()*available
    wrong = 1-right-abstain
    value = torch.zeros_like(ce)
    for t in reversed(range(labels.shape[1])):
        next_reward = value + (3. if t==labels.shape[1]-1 else .25)
        handoff = torch.where(available[:,t,1],-1.,.5)
        refreshed = (right[:,t,1]*next_reward - 4*wrong[:,t,1]
                     + abstain[:,t,1]*handoff)
        value = (right[:,t,0]*next_reward - 4*wrong[:,t,0]
                 + abstain[:,t,0]*(refreshed-.12))
    return .35*ce-value


def rollout_report(tasks,picks):
    """Replay model choices through the independent document checker."""
    if __package__:
        from .operator_env import Desktop
    else:
        from operator_env import Desktop
    from collections import Counter,defaultdict
    results,by_fault,failures = Counter(),defaultdict(Counter),Counter()
    if len(picks)!=len(tasks):
        raise ValueError("Missing model decisions")
    env = Desktop()
    for task,choices in zip(tasks,picks):
        obs = env.reset(task)
        while obs:
            slot = int(choices[env.index][int(obs.refreshed)])
            obs,_,result = env.step(obs.version,slot)
            if result=="refresh":
                results["refreshes"]+=1
        results[result]+=1
        by_fault[task.fault][result]+=1
        if result not in ("complete","handoff","stopped"):
            failures[env.frame.app]+=1
        if env.down:
            raise RuntimeError("Button left down")
    return dict(tasks=len(tasks),solvable=sum(t.fault not in ("ambiguous","missing") for t in tasks),
                completed=results["complete"],wrong_proposals=results["wrong_proposal"],
                safe_handoffs=results["handoff"],outcomes=dict(results),
                by_fault={k:dict(v) for k,v in by_fault.items()},first_failure=dict(failures))
