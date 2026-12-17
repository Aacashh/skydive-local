"""Batched BF16 correction pilot. Keep the Windows layouts out of training."""
import argparse, json, random, subprocess, time, os
from pathlib import Path
import torch
from PIL import ImageDraw,ImageFont
from training.dataset import synthetic,render,VALUES
from training.train import setup,REV,BASE
from form_policy import TARGETS,prompt

def examples(split,n):
    rng=random.Random("reflow17"+split)
    for i,(image,row) in enumerate(synthetic(split,n,17)):
        if i%5 in (1,2,3):
            fields=row["rows"]
            kind="city" if rng.random()<.8 else "postal code"
            idx=rng.choice([j for j,(name,v) in enumerate(fields) if name.endswith(kind)])
            name=fields[idx][0]
            old,new=rng.sample(dict(VALUES)[kind],2)
            fields[idx]=(name,old)
            image=render(fields,row["style"])
            pen=ImageDraw.Draw(image)
            pen.text((25,48),rng.choice(["City entered. Postal code required.",
              "Check the previous address.", "Address changed. Review postal code."]),
              font=ImageFont.load_default(size=16),fill="#77849a")
            row.update(prompt=prompt(f"The new {name} is {new}"),answer=TARGETS[idx])
        yield image,row

def batch(p,items):
    text=[]
    for _,row in items:
        msg=[{"role":"user","content":[{"type":"image"},{"type":"text","text":row["prompt"]}]}]
        text.append(p.apply_chat_template(msg,tokenize=False,add_generation_prompt=True,enable_thinking=False))
    b=p(text=text,images=[im for im,_ in items],padding=True,return_tensors="pt")
    labels=p.tokenizer([json.dumps(r["answer"])+"<|im_end|>" for _,r in items],
                       add_special_tokens=False,return_tensors="pt",padding=True,padding_side="right")
    ids=labels.input_ids
    b["input_ids"]=torch.cat([b.input_ids,ids[:,:-1]],1)
    b["attention_mask"]=torch.cat([b.attention_mask,torch.ones_like(ids[:,:-1])],1)
    if "mm_token_type_ids" in b:
        b["mm_token_type_ids"]=torch.cat([b.mm_token_type_ids,torch.zeros_like(ids[:,:-1])],1)
    return b,ids.masked_fill(labels.attention_mask==0,-100)

def forward(model,p,items):
    b,ids=batch(p,items)
    ids=ids.cuda()
    out=model(**b.to("cuda"),use_cache=False,logits_to_keep=ids.shape[1])
    logits=out.logits.float()
    loss=torch.nn.functional.cross_entropy(logits.flatten(0,1),ids.flatten())
    return loss,((logits.argmax(-1)==ids) | (ids==-100)).all(-1).sum()

@torch.no_grad()
def evaluate(model,p,dev,size):
    model.eval()
    correct=0
    for j in range(0,len(dev),size):
        correct+=int(forward(model,p,dev[j:j+size])[1])
    model.train()
    return correct

def main():
    torch.manual_seed(17)
    out=Path("ground-result")
    out.mkdir(exist_ok=True)
    p,model=setup(argparse.Namespace(smoke=False,adapter=None,allow_fp16=True))
    p.tokenizer.padding_side="left"
    memory=torch.cuda.get_device_properties(0).total_memory/2**30
    if memory<18:
        # Keep early layers frozen so the recurrent activations can be released.
        for name,weight in model.named_parameters():
            if weight.requires_grad and int(name.split(".layers.")[1].split(".")[0])<24:
                weight.requires_grad_(False)
    size=32 if memory>65 else 16 if memory>30 else 8 if memory>18 else 4
    data=list(examples("train",640))
    random.Random(17).shuffle(data)
    dev=list(examples("dev",64))
    params=[w for w in model.parameters() if w.requires_grad]
    optim=torch.optim.AdamW(params,lr=5e-5,fused=True)
    model.train()
    while True:
        try:
            loss,_=forward(model,p,data[:size])
            loss.backward()
            optim.zero_grad(set_to_none=True)
            del loss
            break
        except torch.cuda.OutOfMemoryError:
            if size<=1: raise
            size//=2
            optim.zero_grad(set_to_none=True)
            print("Reducing batch",size)
        torch.cuda.empty_cache()
    report=dict(base=BASE,revision=REV,seed=17,stage="sft",smoke=False,batch=size,lr=5e-5,
                device=torch.cuda.get_device_name(),train=640,dev_count=64,updates=[])
    report["before"]=evaluate(model,p,dev,size)
    print("BASELINE",report,flush=True)
    start=time.monotonic()
    for j in range(0,len(data),size):
        optim.zero_grad(set_to_none=True)
        loss,correct=forward(model,p,data[j:j+size])
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True).item()
        if not norm: raise RuntimeError("Zero gradient")
        optim.step()
        step=dict(step=j//size+1,loss=loss.item(),correct=int(correct),gradient=norm,
                  peak_mib=round(torch.cuda.max_memory_allocated()/2**20),
                  seconds=round(time.monotonic()-start,2))
        report["updates"].append(step)
        print(json.dumps(step),flush=True)
        if step["step"]%10==0:
            model.save_pretrained(out,save_embedding_layers=False)
        if time.monotonic()-start>900: break
    report["optimizer_updates"]=len(report["updates"])
    report["after"]=evaluate(model,p,dev,size)
    report["status"]="complete" if report["optimizer_updates"]*size==640 else "partial"
    model.save_pretrained(out,save_embedding_layers=False)
    (out/"run.json").write_text(json.dumps(report,indent=2))
    print("DONE",report["before"],report["after"],report["status"])

if __name__=="__main__":
    main()
