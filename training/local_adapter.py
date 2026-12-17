"""Build an isolated Ollama model directory for a Qwen3.5 language MLP adapter."""
import hashlib
import json
from pathlib import Path
import shutil
import sys

import gguf
import numpy as np
from safetensors.numpy import load_file


def build(folder, checkpoint=None):
    home = Path.home()/".ollama/models"
    path = Path("manifests/registry.ollama.ai/library/qwen3.5/4b")
    raw = (home/path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != "e0b8c85c75aad2573ff49bec177ebb1013772fba665a53d64c04266439a2222d":
        raise ValueError("Baseline model changed")
    manifest = json.loads(raw)
    dest = folder/"blobs"
    dest.mkdir(parents=True,exist_ok=True)
    (folder/path).parent.mkdir(parents=True,exist_ok=True)
    for layer in [manifest["config"], *manifest["layers"]]:
        name = layer["digest"].replace(":", "-")
        src = home/"blobs"/name
        if src.is_file() and not (dest/name).exists():
            shutil.copyfile(src,dest/name)
    temp = folder/"adapter.gguf"
    w = gguf.GGUFWriter(temp,"qwen35")
    w.add_type("adapter")
    w.add_string("adapter.type","lora")
    w.add_float32("adapter.lora.alpha",32.)
    tensors = {}
    if checkpoint:
        cfg = json.loads((checkpoint/"adapter_config.json").read_text())
        if cfg["r"] != 16 or cfg["lora_alpha"] != 32:
            raise ValueError("Wrong adapter configuration")
        tensors = load_file(str(checkpoint/"adapter_model.safetensors"))
    for i in range(32):
        for name in ("up","down","gate"):
            x,y = (9216,2560) if name=="down" else (2560,9216)
            for suffix,shape in (("A",(16,x)),("B",(y,16))):
                key = f"base_model.model.model.language_model.layers.{i}.mlp.{name}_proj.lora_{suffix}.weight"
                a = tensors.pop(key).astype(np.float16) if checkpoint else np.zeros(shape,np.float16)
                if a.shape != shape or not np.isfinite(a).all():
                    raise ValueError(key)
                w.add_tensor(f"blk.{i}.ffn_{name}.weight.lora_{suffix.lower()}",a)
    if tensors:
        raise ValueError("Unexpected adapter tensors")
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    sha = hashlib.sha256(temp.read_bytes()).hexdigest()
    manifest["layers"] = [l for l in manifest["layers"] if l["mediaType"].startswith("application/vnd.ollama.image.")]
    manifest["layers"].append(dict(mediaType="application/vnd.ollama.image.adapter",
                                    digest="sha256:"+sha,size=temp.stat().st_size))
    temp.replace(dest/("sha256-"+sha))
    (folder/path).write_text(json.dumps(manifest),encoding="utf-8")
    print("Adapter",sha,flush=True)


if __name__=="__main__":
    build(Path(sys.argv[1]),Path(sys.argv[2]) if len(sys.argv)>2 else None)
