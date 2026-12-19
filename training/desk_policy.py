"""Policy scoring for desk training: batched logits over the letter tokens.

Factored out of desk_train.py (06-refactor.md section 5).  torch and
transformers are imported lazily inside the functions that need them, so this
module is importable on a CPU-only audit host; the scoring closure itself only
needs an injected processor and model.
"""


def letter_tokens(processor, letters):
    """One token id per action letter; asserts single-token encodings."""
    ids = [processor.tokenizer.encode(x, add_special_tokens=False) for x in letters]
    if any(len(x) != 1 for x in ids) or len({x[0] for x in ids}) != len(ids):
        raise ValueError("Expected a unique single token for each action")
    return [x[0] for x in ids]


def build_scorer(processor, model, tokens, device="cuda"):
    """Return policy(views) -> (batch, len(tokens)) float logits at the last token.

    Mirrors the trainer's original batched scoring: chat template with the
    image plus prompt, left padding, logits_to_keep=1, float32 logits gather
    over the letter tokens.
    """
    def policy(views):
        images, prompts = zip(*views)
        texts = [processor.apply_chat_template(
            [dict(role="user", content=[dict(type="image"), dict(type="text", text=p)])],
            tokenize=False, add_generation_prompt=True, enable_thinking=False)
            for p in prompts]
        batch = processor(text=texts, images=list(images), padding=True,
                          return_tensors="pt").to(device)
        return model(**batch, use_cache=False, logits_to_keep=1).logits[:, -1, tokens].float()
    return policy


def choose_actions(logits, sample=False, legal=None):
    """Map batched logits to (actions, selected log-probs) lists.

    Samples from a Categorical over the legal choices when `sample` is true,
    else takes the argmax — the original trainer's action selection.  The
    selected log-prob is normalized over exactly the legal choices, matching
    the update-time normalization so rollout and update can be compared.
    torch is imported lazily.
    """
    import torch
    if legal is not None:
        mask = torch.tensor(list(legal), dtype=torch.bool, device=logits.device)
        if not bool(mask.any()):
            raise ValueError("no legal choices")
        logits = logits.masked_fill(~mask, float("-inf"))
    if sample:
        dist = torch.distributions.Categorical(logits=logits)
        actions = dist.sample()
        logps = dist.log_prob(actions)
    else:
        actions = logits.argmax(-1)
        logps = torch.log_softmax(logits.float(), dim=-1).gather(
            1, actions[:, None]).flatten()
    return actions.tolist(), logps.tolist()


def greedy_selector(policy):
    """Per-view greedy action selector wrapping the batched scorer.

    This is the policy callable desk_eval expects: one view in, one action out.
    """
    def greedy(view):
        return int(policy([view]).argmax(-1).item())
    return greedy
