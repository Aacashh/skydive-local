"""Local visual second opinion. Only the four proposed button crops are accepted."""
import base64
import io
import json
from pathlib import Path
import sys
import re
from time import perf_counter

from PIL import Image

ROOT = Path(__file__).resolve().parent/"output"


def load(adapter=None):
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    from peft import PeftModel
    path = ROOT/"owl-base"
    processor = AutoProcessor.from_pretrained(path,local_files_only=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(path,dtype=torch.float16,
            attn_implementation="sdpa",device_map={"":"cuda"},local_files_only=True)
    if adapter:
        if not re.fullmatch(r"aakash-(?:a100|h100|l4|t4)-[0-9a-f]{10}/(?:supervised|reward)",adapter):
            raise ValueError("Invalid run name")
        from owl_recipe import PROMPT
        template = PROMPT
    else:
        template = "Which of these four buttons is {name}? Left to right: A, B, C, D. E if missing. Answer one letter."
    model = PeftModel.from_pretrained(model,ROOT/(adapter or "aakash-owl-17a/reward"),local_files_only=True).eval()
    tokens = [processor.tokenizer.encode(t,add_special_tokens=False)[0] for t in "ABCDE"]

    @torch.inference_mode()
    def predict(image,name):
        if image.size!=(512,128):
            raise ValueError("Wrong button strip size")
        prompt = template.format(name=name)
        chat = [dict(role="user",content=[dict(type="image"),dict(type="text",text=prompt)])]
        text = processor.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
        inp = processor(text=[text],images=[image],return_tensors="pt").to("cuda")
        z = model(**inp,use_cache=False,logits_to_keep=1).logits[0,-1,tokens].float()
        if not torch.isfinite(z).all():
            return 4
        return z.argmax().item()
    return predict


if __name__=="__main__":
    start = perf_counter()
    predict = load(sys.argv[sys.argv.index("--adapter")+1] if "--adapter" in sys.argv else None)
    if "--test" in sys.argv:
        import os
        import torch
        from owl_windows import samples
        print("Loaded",round(perf_counter()-start,2),flush=True)
        os.chdir(ROOT.parent/"generated"/"windows")
        correct = 0
        times = []
        for image,name,_,label in samples(json.loads(Path("panels.json").read_text()),False,100):
            start = perf_counter()
            correct += predict(image,name)==label
            times.append(perf_counter()-start)
        sys.path.insert(0,str(ROOT.parent.parent))
        from windows_vision import options_for, button_strip
        replay = {}
        for panel,data in json.loads(Path("panels.json").read_text()).items():
            image = Image.open(panel+".png").convert("RGB")
            choices = [(row["name"],row["box"]) for row in data["items"]]
            for name,_ in choices:
                options,expected = options_for(name,choices)
                tile = button_strip([image.crop(box) for _,box in options])
                replay[panel+"/"+name] = predict(tile,name)==expected
        from windows_visual_env import evaluate
        episodes = evaluate(Path.cwd(),predict)
        print(json.dumps(dict(correct=correct,replay=replay,episodes=episodes,seconds=round(sum(times),2),median=sorted(times)[50],
                              p95=sorted(times)[94],gpu=torch.cuda.get_device_name(),
                              peak_allocated_mib=round(torch.cuda.max_memory_allocated()/2**20))))
    else:
        print("ready",flush=True)
        for line in sys.stdin:
            item = json.loads(line)
            if item=={"reset":True}:
                print("ready",flush=True)
                continue
            image = Image.open(io.BytesIO(base64.b64decode(item["image"]))).convert("RGB")
            answer = predict(image,item["name"])
            del image,item,line
            print(answer,flush=True)
