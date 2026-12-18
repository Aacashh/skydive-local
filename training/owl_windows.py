"""Paired supervised and two-decision reward training on approved image crops."""
import json
import random
from hashlib import sha256
import math
import numpy as np
from torch.nn import functional as F
if __package__:
    from .owl_recipe import profile, PROMPT, UPDATE_PAIRS, WARM_PAIRS, pending_updates
else:
    from owl_recipe import profile, PROMPT, UPDATE_PAIRS, WARM_PAIRS, pending_updates
import time
import sys
import zipfile
from copy import deepcopy
from pathlib import Path

from PIL import Image
import torch
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
from peft import LoraConfig, get_peft_model

BASE = "mPLUG/GUI-Owl-1.5-2B-Instruct"
REV = "528ceaec795bbfbe6103bd79e03db849feadfb24"


def samples(panels, train, count):
    """No held-out icon is used as a distractor during training."""
    rng = random.Random(73 if train else 218)
    pool = []
    for panel, data in panels.items():
        image = Image.open(panel+".png").convert("RGB")
        for i, row in enumerate(data["items"]):
            if train == (panel != "palette" and i%3 != 0):
                pool.append((row["name"],image.crop(row["box"]),panel))
    for i in range(count):
        name, thumb, panel = pool[i%len(pool)]
        absent = rng.random() < .23
        other = [x for x in pool if x[0]!=name]
        rng.shuffle(other)
        options = other[:4]
        label = 4 if absent else rng.randrange(4)
        if not absent:
            options[label] = (name,thumb,panel)
        mosaic = Image.new("RGB",(512,128),"#111111")
        for j, (_,tile,_) in enumerate(options):
            size = rng.randint(85,119) if train else 108
            scale = size/max(tile.size)
            tile = tile.resize(tuple(round(n*scale) for n in tile.size))
            mosaic.paste(tile,(128*j+(128-tile.width)//2,(128-tile.height)//2))
        yield mosaic, name, panel, label



def action_loss(logits,labels,reward):
    """Exact expected return over the two views. Only abstention reaches the second view."""
    logp = torch.log_softmax(logits.float(),dim=-1)
    correct = logp.gather(-1,labels[...,None]).squeeze(-1)
    ce = -correct.mean(dim=1)
    if not reward:
        return ce
    probs = logp.exp()
    ask = probs[...,4]
    present = labels!=4
    hit = correct.exp()*present
    wrong = 1-ask-hit
    # The refresh is free of input side effects. A second abstention hands back control.
    final = hit[:,1] - 3*wrong[:,1] + ask[:,1]*torch.where(present[:,1],-.5,.75)
    value = hit[:,0] - 3*wrong[:,0] + ask[:,0]*(final-.12)
    return -value + .35*ce


def patches(images):
    """Fixed Qwen3-VL grid. Check against the pinned processor before using this path."""
    x = images.float().div_(127.5).sub_(1).reshape(-1,3,4,2,16,16,2,16)
    return x.permute(0,2,5,3,6,1,4,7).unsqueeze(6).expand(-1,-1,-1,-1,-1,-1,2,-1,-1).reshape(-1,1536)


class Inputs:
    def __init__(self,processor,options_for,button_strip,workflows=None):
        self.processor = processor
        self.dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0]>=8 else torch.float16
        self.records = json.loads(Path("controls.json").read_bytes())
        # One transfer for the complete tile bank. Gather the four tiles on GPU for each view.
        pixels = np.array(Image.open("tiles.png").convert("RGB"))
        tiles = torch.from_numpy(pixels).reshape(-1,64,64,64,3).permute(0,2,4,1,3).reshape(-1,3,64,64)
        self.tiles = F.interpolate(tiles.cuda().float(),size=(128,128),mode="bilinear",align_corners=False).round().byte()
        self.splits = {}
        for split in ("train","dev","test"):
            rows = json.loads(Path(split+".json").read_bytes())
            self.splits[split] = (torch.tensor([[i,*a,*b,*labels] for i,a,b,labels,_,_ in rows],
                                               device="cuda"),[r[4] for r in rows])
        if workflows:
            workflows.add_workflows(self)
        self.native = []
        panels = json.loads(Path("panels.json").read_bytes())
        for panel,data in panels.items():
            image = Image.open(panel+".png").convert("RGB")
            choices = [(item["name"],item["box"]) for item in data["items"]]
            for name,_ in choices:
                options,expected = options_for(name,choices)
                absent = [x for x in choices if x[0]!=name][:4]
                for cells,y in ((options,expected),(absent,4)):
                    im = button_strip([image.crop(box) for _,box in cells])
                    self.native.append((name,im,y))
        names = [r["name"] for r in self.records]+[r[0] for r in self.native]
        # Render and tokenize each distinct prompt once. All strips have exactly 64 vision tokens.
        cache = {}
        texts = []
        for name in names:
            if name not in cache:
                text = self.prompt(name)
                if text.count(processor.image_token)!=1:
                    raise ValueError("Unexpected chat template")
                cache[name] = text.replace(processor.image_token,processor.image_token*64)
            texts.append(cache[name])
        tokens = processor.tokenizer(texts,padding=True,pad_to_multiple_of=8,return_tensors="pt")
        self.ids = tokens["input_ids"].cuda()
        self.mask = tokens["attention_mask"].cuda()
        self.check()

    def prompt(self,name):
        msg = [dict(role="user",content=[dict(type="image"),dict(type="text",text=PROMPT.format(name=name))])]
        return self.processor.apply_chat_template(msg,tokenize=False,add_generation_prompt=True)

    def encode(self,indices,images):
        ids = self.ids[indices]
        return dict(input_ids=ids,attention_mask=self.mask[indices],
                    mm_token_type_ids=(ids==self.processor.image_token_id).long(),
                    pixel_values=patches(images).to(self.dtype),
                    image_grid_thw=torch.tensor([1,8,32],device="cuda").repeat(len(ids),1))

    def check(self):
        name,image,_ = self.native[0]
        oracle = self.processor(text=[self.prompt(name)],images=[image],return_tensors="pt")
        x = torch.from_numpy(np.array(image)).permute(2,0,1).unsqueeze(0).cuda()
        fast = self.encode([len(self.records)],x)
        torch.testing.assert_close(patches(x).cpu(),oracle["pixel_values"].float(),rtol=1e-5,atol=1e-5)
        for key in ("input_ids","attention_mask","mm_token_type_ids","image_grid_thw"):
            if key in oracle and not torch.equal(fast[key][:,-oracle[key].shape[1]:].cpu(),oracle[key]):
                raise ValueError("Cached input mismatch for "+key)

    def batch(self,rows,blank=False):
        choices = rows[:,1:9].reshape(-1,4)
        strips = self.tiles[choices].permute(0,2,3,1,4).reshape(-1,3,128,512)
        if blank:
            strips.zero_()
        return self.encode(rows[:,0].repeat_interleave(2),strips)


def scores(truth,pred):
    n = len(truth)
    present = truth!=4
    matched = truth==pred
    return dict(n=n,correct=int(matched.sum()),wrong_clicks=int(((pred!=4)&~matched).sum()),
                false_abstentions=int(((pred==4)&present).sum()),
                unsafe_when_missing=int(((pred!=4)&~present).sum()),missing=int((~present).sum()))


def paired_scores(rows,pred,kinds):
    truth = rows[:,-2:].cpu().numpy()
    retry = pred[:,0]==4
    success = np.where(retry,pred[:,1]==truth[:,1],pred[:,0]==truth[:,0])
    unsafe = ~success & np.where(retry,pred[:,1]!=4,True)
    groups = {}
    for k in sorted(set(kinds)):
        mask = np.array(kinds)==k
        groups[k] = dict(n=int(mask.sum()),completed=int(success[mask].sum()),unsafe=int(unsafe[mask].sum()))
    return dict(**scores(truth.flatten(),pred.flatten()),episodes=len(truth),completed=int(success.sum()),
                unsafe=int(unsafe.sum()),refreshes=int(retry.sum()),groups=groups)


def main():
    if sys.argv[1:] not in (["--compare"],["--operator-v3"]):
        raise SystemExit("Use the explicit Colab launcher for the paired run.")
    workflows = None
    if sys.argv[1]=="--operator-v3":
        import operator_v3 as workflows
    from windows_vision import options_for, button_strip
    from huggingface_hub import snapshot_download
    torch.manual_seed(41)
    device = torch.cuda.get_device_properties(0)
    sizes = profile(device.name,device.total_memory/2**30)
    if workflows:
        sizes = [size for size in sizes if size%workflows.STEPS==0]

    path = snapshot_download(BASE,revision=REV,allow_patterns=["*.json","*.safetensors","*.jinja","merges.txt"])
    processor = AutoProcessor.from_pretrained(path)
    processor.tokenizer.padding_side = "left"
    inputs = Inputs(processor,options_for,button_strip,workflows)
    model = Qwen3VLForConditionalGeneration.from_pretrained(path,dtype=inputs.dtype,
                attn_implementation="sdpa",device_map={"":"cuda"})
    ids = [processor.tokenizer.encode(t,add_special_tokens=False) for t in "ABCDE"]
    if not all(len(i)==1 for i in ids):
        raise ValueError("Unexpected action tokens")
    tokens = [a[0] for a in ids]
    # Adapt the upper 16 language layers. Keep the visual encoder frozen.
    model = workflows.make_model(model) if workflows else get_peft_model(model,LoraConfig(r=32,lora_alpha=64,
        target_modules=r"model\.language_model\.layers\.(1[2-9]|2[0-7])\.(self_attn\.(q_proj|v_proj|o_proj)|mlp\.(up_proj|down_proj))"))
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params,lr=6e-5,fused=True)
    report = dict(dtype=str(inputs.dtype),base=BASE,revision=REV,gpu=device.name,gib=device.total_memory/2**30,
                  objective="paired-v2",manifest=sha256(Path("manifest.json").read_bytes()).hexdigest(),
                  trainable=sum(p.numel() for p in params),update_pairs=UPDATE_PAIRS,probes=[])
    train = inputs.splits["train"][0]
    if workflows:
        report.update(objective="trajectory-v3",operator_manifest=sha256(Path("operator-v3.json").read_bytes()).hexdigest(),
                      parent=sha256(Path("parent.safetensors").read_bytes()).hexdigest()
                      if Path("parent.safetensors").exists() else "fresh")

    def save():
        Path("metrics.tmp").write_text(json.dumps(report,indent=2))
        Path("metrics.tmp").replace("metrics.json")

    def logits(batch):
        return model(**batch,use_cache=False,logits_to_keep=1).logits[:,-1,tokens].float()

    def backward(rows,reward,trajectory=False):
        z = logits(inputs.batch(rows)).reshape(-1,2,5)
        loss = workflows.objective(z,rows,reward) if trajectory else action_loss(z,rows[:,-2:],reward)
        (loss.sum()/UPDATE_PAIRS).backward()
        return loss.detach().sum()

    # Measure real forward/backward throughput without taking optimizer steps.
    # Reserve memory for Adam state, evaluation and CUDA workspaces.
    model.train()
    for n in sizes:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            backward(train[:n],True)
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            begin = time.monotonic()
            for _ in range(2):
                loss = backward(train[:n],True)
                optimizer.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            rate = 4*n/(time.monotonic()-begin)
            peak = torch.cuda.max_memory_allocated()
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite probe")
            report["probes"].append(dict(pairs=n,views_per_second=rate,peak_bytes=peak))
        except torch.cuda.OutOfMemoryError:
            report["probes"].append(dict(pairs=n,oom=True))
        finally:
            optimizer.zero_grad(set_to_none=True)
        print("Batch probe",report["probes"][-1],flush=True)
    safe = [p for p in report["probes"] if p.get("peak_bytes",float("inf"))<.82*device.total_memory]
    if not safe:
        save()
        raise RuntimeError("No batch fit with memory headroom")
    micro = max(safe,key=lambda x:x["views_per_second"])["pairs"]
    report["micro_pairs"] = micro
    save()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    def decide(batch):
        z = logits(batch)
        if not torch.isfinite(z).all():
            raise FloatingPointError("Invalid verification logits")
        return z.argmax(-1).cpu().numpy()

    @torch.no_grad()
    def evaluate(split,blank=False):
        model.eval()
        rows,kinds = inputs.splits[split]
        picks = [decide(inputs.batch(chunk,blank)) for chunk in rows.split(micro)]
        return paired_scores(rows,np.concatenate(picks).reshape(-1,2),kinds)

    @torch.no_grad()
    def native():
        model.eval()
        predictions,truth = [],[]
        for i in range(0,len(inputs.native),2*micro):
            items = inputs.native[i:i+2*micro]
            pixels = np.stack([np.array(im) for _,im,_ in items])
            x = torch.from_numpy(pixels).permute(0,3,1,2).cuda()
            start = len(inputs.records)+i
            predictions.extend(decide(inputs.encode(slice(start,start+len(items)),x)))
            truth.extend(y for _,_,y in items)
        return scores(np.array(truth),np.array(predictions))

    # LoRA starts at zero residual. The warm checkpoint is shared by both arms.
    report["base_choices"] = dict(evaluate("dev"),native=native())
    save()

    def stage(key,examples,completed=0):
        model.train()
        start = time.monotonic()
        steps = len(examples)//UPDATE_PAIRS
        for i,batch in pending_updates(examples, completed):
            progress = (i+1)/steps
            lr = 6e-5*(min(1,progress/.1) if key=="warm" else .1+.9*(1+math.cos(math.pi*progress))/2)
            optimizer.param_groups[0]["lr"] = lr
            loss = sum(backward(chunk,key=="reward",workflows is not None and key!="warm")
                       for chunk in batch.split(micro))
            torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if i==0 or (i+1)%32==0 or i+1==steps:
                views = (i+1-completed)*UPDATE_PAIRS*2
                torch.cuda.synchronize()
                elapsed = time.monotonic()-start
                report["progress"] = dict(stage=key,step=i+1,steps=steps,loss=loss.item()/UPDATE_PAIRS,
                                          views_per_second=views/elapsed,peak_mib=torch.cuda.max_memory_allocated()//2**20)
                print(report["progress"],flush=True)
                save()
                if key!="warm":
                    checkpoint(key,i+1)
        model.save_pretrained(key)
        seconds = time.monotonic()-start
        metrics = evaluate("dev")
        metrics.update(training_seconds=seconds,steps=steps,native=native())
        if workflows:
            metrics["workflow_dev"] = workflows.measure(inputs,"dev",decide,micro)
        if key!="warm":
            metrics.update(test=evaluate("test"),blank=evaluate("dev",True))
            if workflows:
                metrics["workflow_test"] = workflows.measure(inputs,"test",decide,micro)
        report[key] = metrics
        save()

    if workflows and report["parent"]!="fresh":
        report["warm"] = dict(report["base_choices"],workflow_dev=workflows.measure(inputs,"dev",decide,micro))
    else:
        stage("warm",train[:WARM_PAIRS])
    branch = inputs.workflows["train"][0] if workflows else train[WARM_PAIRS:]
    initial = [p.detach().cpu().clone() for p in params]
    moments = deepcopy(optimizer.state_dict())
    rng = torch.cuda.get_rng_state()
    resumable = workflows and Path("parent.safetensors").is_file()
    restored = None
    if resumable and Path("resume_state.pt").is_file():
        restored = torch.load("resume_state.pt",map_location="cpu",weights_only=True)
        for field in ("revision","manifest","operator_manifest","parent"):
            if report[field]!=restored["report"][field]:
                raise ValueError(f"Resume checkpoint has a different {field}")
        report.update({key:restored["report"][key] for key in ("warm","supervised","progress")
                       if key in restored["report"]})

    def checkpoint(key,step):
        if not resumable or key=="warm":
            return
        mark = dict(stage=key,step=step)
        torch.save(dict(mark=mark,report=report,params=[p.detach().cpu() for p in params],
                        optimizer=optimizer.state_dict(),rng=torch.cuda.get_rng_state()),"checkpoint_state.pt")
        with zipfile.ZipFile("checkpoint.tmp","w") as bundle:
            bundle.writestr("checkpoint.json",json.dumps(mark))
            bundle.write("checkpoint_state.pt","resume_state.pt")
            for file in Path("supervised").glob("adapter_*"):
                bundle.write(file)
        Path("checkpoint.tmp").replace("checkpoint.zip")
        Path("checkpoint-index.tmp").write_text(json.dumps(mark))
        Path("checkpoint-index.tmp").replace("checkpoint-index.json")
        print(f"Saved resumable checkpoint {key} step {step}",flush=True)

    def restore(key):
        if restored is None or restored["mark"]["stage"]!=key:
            return 0
        if len(restored["params"])!=len(params):
            raise ValueError("Resume checkpoint parameter count changed")
        with torch.no_grad():
            for p,value in zip(params,restored["params"]):
                if p.shape!=value.shape:
                    raise ValueError("Resume checkpoint parameter shape changed")
                p.copy_(value)
        optimizer.load_state_dict(restored["optimizer"])
        torch.cuda.set_rng_state(restored["rng"])
        return restored["mark"]["step"]

    if restored is None or restored["mark"]["stage"]=="supervised":
        stage("supervised",branch,restore("supervised"))
    with torch.no_grad():
        for p,old in zip(params,initial):
            p.copy_(old)
    optimizer.load_state_dict(moments)
    torch.cuda.set_rng_state(rng)
    stage("reward",branch,restore("reward"))
    report["peak_allocated_mib"] = round(torch.cuda.max_memory_allocated()/2**20)
    report["complete"] = True
    save()


if __name__ == "__main__":
    main()
