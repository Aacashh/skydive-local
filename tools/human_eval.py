"""Offline replay through Live's speech detector and local voice providers."""
import argparse
import json
import os
from pathlib import Path
from threading import Event
from time import perf_counter

import av
import numpy as np
from app.local_voice import capture, Detector
from app import voice_models as voices

MODELS = {**{v:k for k,v in voices.MOON.items()}, "whisper":voices.WHISPER,
          "desktop":voices.DESKTOP, "cohere":voices.COHERE, **{k.split()[2]:k for k in voices.QWEN}}


def read_audio(path):
    resample = av.AudioResampler(format="flt", layout="mono", rate=16000)
    with av.open(str(path)) as source:
        frames = [x.to_ndarray().ravel() for f in source.decode(audio=0)
                  for x in resample.resample(f)]
        frames.extend(x.to_ndarray().ravel() for x in resample.resample(None))
    return np.concatenate(frames)


def clips(path):
    audio = np.pad(read_audio(path), (0, 16384))
    frames = iter(audio[i:i+512] for i in range(0,len(audio),512))
    offset = 0
    def blocks():
        nonlocal offset
        for frame in frames:
            offset += len(frame)
            yield frame
    stream = blocks()
    session = voices.vad()
    while offset < len(audio):
        result = capture(stream, Detector(session), lambda:None, lambda msg:None,
                         Event(), silence=16)
        if result:
            samples = result[0]
            yield round((offset-len(samples))/16000, 3), samples


def replay(model, samples):
    if getattr(model, 'streaming', False):
        return model.stream((samples[i:i+512] for i in range(0,len(samples),512)), lambda s:None)
    heard = []
    model.decode(samples, report=lambda raw,why:heard.append(raw))
    return heard[-1] if heard else ""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="*", default=["desktop","whisper","small","medium"])
    parser.add_argument("--folder", type=Path, default=Path("huma_eval_audio"))
    parser.add_argument("--out", type=Path, default=Path("runs/human-eval"))
    parser.add_argument("--references", type=Path, default=Path("human_references.json"))
    parser.add_argument("--template", type=Path, help="Write blank references and exit")
    args = parser.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    data = [(p.name,t,a) for p in sorted(args.folder.iterdir())
            if p.suffix.lower() in (".m4a",".wav",".mp3",".flac") for t,a in clips(p)]
    if not data:
        parser.error("No speech clips found")
    if args.template:
        with args.template.open("x",encoding="utf8") as f:
            json.dump([dict(file=n,start=t,reference=None) for n,t,_ in data],f,indent=2)
        return
    from tools.human_score import score
    out = args.out
    refs = json.loads(args.references.read_text(encoding="utf-8-sig"))
    if sorted((r["file"],r["start"]) for r in refs) != sorted((n,t) for n,t,_ in data):
        parser.error("The clips differ from the references. Create a new --template and review it first.")
    completed = []
    out.mkdir(parents=True,exist_ok=True)
    for key in args.models:
        if key not in MODELS:
            parser.error("Choose from "+", ".join(MODELS))
        model = None
        try:
            model = voices.load_voice(MODELS[key],Event())
            print(model.device,flush=True)
            rows = []
            for name,t,a in data:
                start = perf_counter()
                raw = replay(model,a)
                ms = round(1000*(perf_counter()-start))
                rows.append(dict(file=name,start=t,seconds=round(len(a)/16000,3),
                                 text=raw,ms=ms))
                print(name,t,ms,raw,flush=True)
            (out/(key+".json")).write_text(json.dumps(rows,indent=2,ensure_ascii=False),encoding="utf8")
            completed.append(key)
        except Exception as exc:
            print(key,"failed",exc,flush=True)
        finally:
            if model:
                model.close()
    if completed:
        score(completed,args.references,args.folder,out)
    if len(completed)!=len(args.models):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
