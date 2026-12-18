"""Launch 2 additions to GUI-Owl. Training is only called through the explicit launcher."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

if __package__:
    from .operator_data import SIZES, KEYS, tasks, rowset
    from .operator_env import STEPS
    from .operator_objective import trajectory_loss, rollout_report
else:
    from operator_data import SIZES, KEYS, tasks, rowset
    from operator_env import STEPS
    from operator_objective import trajectory_loss, rollout_report


def add_workflows(inputs):
    """Append synthetic controls only after indexing the v2 bank. Keep regression inputs intact."""
    manifest = json.loads(Path("operator-v3.json").read_bytes())
    raw = Path("operator-v3.png").read_bytes()
    if sha256(raw).hexdigest()!=manifest["atlas_sha256"]:
        raise ValueError("Unexpected workflow tile atlas")
    im = np.array(Image.open("operator-v3.png").convert("RGB"))
    tiles = torch.from_numpy(im).reshape(-1,64,64,64,3).permute(0,2,4,1,3).reshape(-1,3,64,64)
    tiles = F.interpolate(tiles.float(),size=(128,128),mode="bilinear",align_corners=False).round().byte()
    offset = len(inputs.records)
    inputs.tiles = torch.cat((inputs.tiles[:offset],tiles[:len(KEYS)*18].to(inputs.tiles.device)))
    inputs.records.extend({"name":name} for _ in range(18) for _,name in KEYS)
    inputs.workflows = {}
    from dataclasses import asdict
    for split in SIZES:
        fixtures = list(tasks(split))
        bank = []
        digest = sha256()
        for fixture in fixtures:
            rows = list(rowset(fixture,split))
            digest.update(json.dumps([asdict(fixture),rows],sort_keys=True).encode())
            bank.extend(rows)
        if digest.hexdigest()!=manifest[split]["sha256"]:
            raise ValueError("Different workflow distribution for "+split)
        bank = torch.tensor(bank,device=inputs.tiles.device)
        bank[:,:9] += offset
        inputs.workflows[split] = (bank,fixtures)


def objective(logits,rows,rl):
    """Batch boundaries must preserve trajectories, including on the smallest GPU."""
    if len(rows)%STEPS:
        raise ValueError("Split workflow")
    z = logits.reshape(-1,STEPS,2,5)
    truth = rows[:,-2:].reshape(-1,STEPS,2)
    return trajectory_loss(z,truth,rl=rl)*STEPS


@torch.no_grad()
def measure(inputs,split,decide,micro):
    rows,fixtures = inputs.workflows[split]
    actions = np.concatenate([decide(inputs.batch(chunk)) for chunk in rows.split(micro)])
    return rollout_report(fixtures,actions.reshape(len(fixtures),STEPS,2))


def make_model(model):
    from peft import LoraConfig,get_peft_model,set_peft_model_state_dict
    from safetensors.torch import load_file
    model = get_peft_model(model,LoraConfig(r=32,lora_alpha=64,
        target_modules=r"model\.language_model\.layers\.(1[2-9]|2[0-7])\.(self_attn\.(q_proj|v_proj|o_proj)|mlp\.(up_proj|down_proj))"))
    path = Path("parent.safetensors")
    if path.is_file():
        from peft import get_peft_model_state_dict
        tensors = load_file(str(path))
        ref = get_peft_model_state_dict(model)
        if tensors.keys()!=ref.keys() or any(tensors[k].shape!=v.shape for k,v in ref.items()):
            raise ValueError("Unexpected parent adapter tensor layout")
        set_peft_model_state_dict(model,tensors)
    return model
