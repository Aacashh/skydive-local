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
from app.vram_budget import query_vram_mib

MODELS = {
    **{v: k for k, v in voices.MOON.items()},
    "whisper": voices.WHISPER,
    "desktop": voices.DESKTOP,
    "desktop_cpu": voices.DESKTOP_CPU,
    "parakeet": voices.PARAKEET,
    "cohere": voices.COHERE,
    **{k.split()[2]: k for k in voices.QWEN},
}


def read_audio(path):
    resample = av.AudioResampler(format="flt", layout="mono", rate=16000)
    with av.open(str(path)) as source:
        frames = [x.to_ndarray().ravel() for f in source.decode(audio=0)
                  for x in resample.resample(f)]
        frames.extend(x.to_ndarray().ravel() for x in resample.resample(None))
    return np.concatenate(frames)


def clips(path, silence=16):
    audio = np.pad(read_audio(path), (0, 16384))
    frames = iter(audio[i:i+512] for i in range(0, len(audio), 512))
    offset = 0
    def blocks():
        nonlocal offset
        for frame in frames:
            offset += len(frame)
            yield frame
    stream = blocks()
    session = voices.vad()
    while offset < len(audio):
        result = capture(stream, Detector(session), lambda: None, lambda msg: None,
                         Event(), silence=silence)
        if result:
            samples = result[0]
            yield round((offset - len(samples)) / 16000, 3), samples


def context_terms_for_clip(ref, active_terms, active_app=None):
    """Update dynamic app/UIA control context, scoping app-less clips locally."""
    if not ref:
        return (list(active_terms) if active_app else []), active_app
    ref_app = ref.get("app")
    if isinstance(ref_app, str) and ref_app.strip():
        app_name = ref_app.strip()
        if active_app is None or app_name.casefold() != active_app.casefold():
            updated = [app_name]
            active_app = app_name
        else:
            updated = list(active_terms)
    elif active_app is not None:
        updated = list(active_terms)
    else:
        updated = []
    seen = {t.casefold() for t in updated}
    for control in ref.get("controls", ()):
        if isinstance(control, (list, tuple)) and len(control) >= 2:
            label = str(control[1]).strip()
            if label and label.casefold() not in seen:
                seen.add(label.casefold())
                updated.append(label)
    return updated, active_app


def replay(model, samples):
    if getattr(model, 'streaming', False):
        return model.stream((samples[i:i+512] for i in range(0,len(samples),512)), lambda s:None)
    heard = []
    model.decode(samples, report=lambda raw,why:heard.append(raw))
    return heard[-1] if heard else ""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="*", default=["desktop", "whisper", "small", "medium"])
    parser.add_argument("--folder", type=Path, default=Path("huma_eval_audio"))
    parser.add_argument("--out", type=Path, default=Path("runs/human-eval"))
    parser.add_argument("--references", type=Path, default=Path("human_references.json"))
    parser.add_argument("--template", type=Path, help="Write blank references and exit")
    parser.add_argument("--dynamic-context", action="store_true",
                        help="Pass active app/UIA control labels to model.update_context()")
    parser.add_argument("--silence", type=int, default=16,
                        help="VAD endpoint silence frames (32 ms each; default 16)")
    args = parser.parse_args()
    if args.silence < 1:
        parser.error("--silence must be a positive integer")
    os.environ["HF_HUB_OFFLINE"] = "1"
    data = [(p.name, t, a) for p in sorted(args.folder.iterdir())
            if p.suffix.lower() in (".m4a", ".wav", ".mp3", ".flac") for t, a in clips(p, silence=args.silence)]
    if not data:
        parser.error("No speech clips found")
    if args.template:
        with args.template.open("x", encoding="utf8") as f:
            json.dump([dict(file=n, start=t, reference=None) for n, t, _ in data], f, indent=2)
        return
    from tools.human_score import score
    out = args.out
    refs = json.loads(args.references.read_text(encoding="utf-8-sig"))
    ref_index = {(r["file"], r["start"]): r for r in refs}
    boundaries_match = sorted((r["file"], r["start"]) for r in refs) == sorted((n, t) for n, t, _ in data)
    if args.silence == 16 and not boundaries_match:
        parser.error("The clips differ from the references. Create a new --template and review it first.")
    completed = []
    out.mkdir(parents=True, exist_ok=True)
    for key in args.models:
        if key not in MODELS:
            parser.error("Choose from " + ", ".join(MODELS))
        model = None
        try:
            vram_before = query_vram_mib(force=True)
            device_arg = "cpu" if key in ("desktop_cpu", "parakeet") else "auto"
            model = voices.load_voice(MODELS[key], Event(), device=device_arg)
            vram_after = query_vram_mib(force=True)
            vram_delta = (
                f" (VRAM delta: {vram_after[1] - vram_before[1]:+d} MiB)"
                if vram_before and vram_after else ""
            )
            print(f"{model.device}{vram_delta}", flush=True)
            rows = []
            current_file = None
            active_terms = []
            active_app = None
            for name, t, a in data:
                if args.dynamic_context and hasattr(model, "update_context"):
                    if name != current_file:
                        current_file = name
                        active_terms = []
                        active_app = None
                    active_terms, active_app = context_terms_for_clip(
                        ref_index.get((name, t)), active_terms, active_app
                    )
                    model.update_context(active_terms)
                start = perf_counter()
                raw = replay(model, a)
                ms = round(1000 * (perf_counter() - start))
                rows.append(dict(file=name, start=t, seconds=round(len(a) / 16000, 3),
                                 text=raw, ms=ms))
                print(name, t, ms, raw, flush=True)
            (out / (key + ".json")).write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf8")
            completed.append(key)
        except Exception as exc:
            print(key, "failed", exc, flush=True)
        finally:
            if model:
                model.close()
    if completed and boundaries_match:
        score(completed, args.references, args.folder, out)
    elif completed:
        print(f"Saved {len(data)} clips (silence={args.silence}); reference boundaries differ so WER scoring skipped.",
              flush=True)
    if len(completed) != len(args.models):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
