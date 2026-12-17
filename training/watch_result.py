"""Watch for one new browser export. Only read expected data files, never execute the archive."""
import json
from pathlib import Path
import time
import zipfile

from training.compare import compare
from training.local_adapter import build


def wait(folder, downloads):
    source=downloads/"sky-ground17-result.zip"
    if source.exists() or folder.exists():
        raise FileExistsError("Existing result, refusing to overwrite")
    print("Waiting for",source,flush=True)
    for _ in range(420):
        if source.exists() and zipfile.is_zipfile(source):
            with zipfile.ZipFile(source) as z:
                if sum(m.file_size for m in z.infolist())>105*1024**2:
                    raise ValueError("Unexpected export size")
                report=json.loads(z.read("run.json"))
                if (report["base"]!="Qwen/Qwen3.5-4B" or report["seed"]!=17 or
                    report["stage"]!="sft" or report["smoke"] or report["optimizer_updates"]<1):
                    raise ValueError("Unexpected run")
                folder.mkdir(parents=True)
                for name in ("run.json","adapter_model.safetensors","adapter_config.json","gpu.csv"):
                    (folder/name).write_bytes(z.read(name))
            compare(folder)
            return
        time.sleep(10)
    raise TimeoutError("No completed Colab export in 70 minutes")


if __name__=="__main__":
    wait(Path("training/output/ground-browser"),Path.home()/"Downloads")
