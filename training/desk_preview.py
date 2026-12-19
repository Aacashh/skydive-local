"""Run the finished AakashDive policy against its recorded desktop simulator."""

import argparse
from concurrent.futures import Future
from copy import copy
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import sys
from threading import Thread
from time import perf_counter
import tkinter as tk
from tkinter import ttk
import traceback
from zipfile import ZipFile

if __package__:
    from .desk_replay import SIMULATOR_FILES, combined_digest
else:
    from desk_replay import SIMULATOR_FILES, combined_digest

from PIL import ImageTk


OUTPUT = Path(__file__).resolve().parent / "output"
RUN = OUTPUT / "aakash-l4-579c846db4"
BASE = "docling-project/DeskForge-Qwen3.5-4B"
REVISION = "72337e2fe9e8489ee324c40ea16da49d14b480ff"


def open_run(folder):
    with ZipFile(folder / "output.zip") as checkpoint:
        metrics = json.loads(checkpoint.read("metrics.json"))
        if not metrics["complete"] or (metrics["base"], metrics["revision"]) != (BASE, REVISION):
            raise ValueError("Expected a finished checkpoint for the pinned DeskForge base.")
        for name in ("adapter_config.json", "adapter_model.safetensors"):
            checkpoint.extract("reward/" + name, folder)

    simulator = folder / "simulator"
    simulator.mkdir(exist_ok=True)
    with ZipFile(folder / "desk.zip") as source:
        names = SIMULATOR_FILES if "simulator" in metrics else ("desk_env.py",)
        sources = {name: source.read(name) for name in names}
        if "simulator" in metrics and combined_digest(sources) != metrics["simulator"]:
            raise ValueError("Simulator source digest does not match the training run.")
        sources["turns.json"] = source.read("turns.json")
        for name, key in (("desk_env.py", "environment"), ("turns.json", "dataset")):
            data = sources[name]
            if key in metrics and sha256(data).hexdigest() != metrics[key]:
                raise ValueError(f"{name} does not match the training run.")
        for name, data in sources.items():
            (simulator / name).write_bytes(data)
    package = "aakashdive_recorded_" + combined_digest(sources)
    spec = spec_from_file_location(package, simulator / "desk_env.py",
                                   submodule_search_locations=[str(simulator)])
    env = module_from_spec(spec)
    sys.modules[spec.name] = env
    spec.loader.exec_module(env)
    return env


class Policy:
    def __init__(self, base_path, adapter_path, letters):
        import torch
        from peft import PeftModel
        from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3_5ForConditionalGeneration

        if not torch.cuda.is_available():
            raise RuntimeError("This preview requires the local CUDA GPU.")
        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(base_path, local_files_only=True)
        self.processor.tokenizer.padding_side = "left"
        tokens = [self.processor.tokenizer.encode(letter, add_special_tokens=False) for letter in letters]
        if any(len(token) != 1 for token in tokens):
            raise ValueError("The DeskForge tokenizer must encode each action as one token.")
        self.tokens = [token[0] for token in tokens]
        quantization = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
        base = Qwen3_5ForConditionalGeneration.from_pretrained(
            base_path, local_files_only=True, quantization_config=quantization,
            dtype=torch.float16, device_map={"": "cuda:0"}, attn_implementation="sdpa",
        )
        self.model = PeftModel.from_pretrained(base, adapter_path, is_trainable=False).eval()
        print(f"Loaded {adapter_path} on {torch.cuda.get_device_name(0)}", flush=True)

    def select(self, image, prompt):
        text = self.processor.apply_chat_template(
            [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        batch = self.processor(text=[text], images=[image], padding=True, return_tensors="pt").to("cuda:0")
        with self.torch.inference_mode():
            logits = self.model(**batch, use_cache=False, logits_to_keep=1).logits[0, -1, self.tokens]
            if not self.torch.isfinite(logits).all():
                raise RuntimeError("The model returned nonfinite action scores.")
            return int(logits.argmax().item())


class Preview:
    def __init__(self, root, env, load_policy):
        self.root, self.env = root, env
        self.policy = None
        self.running = False
        self.seed = tk.StringVar(value="0")
        self.command = tk.StringVar()
        self.status = tk.StringVar(value="Loading the DeskForge base and reward adapter…")
        root.title("AakashDive — trained policy simulator")
        root.minsize(645, 590)
        panel = ttk.Frame(root, padding=16)
        panel.pack(fill="both", expand=True)
        config = ttk.Frame(panel)
        config.pack(fill="x")
        ttk.Label(config, text="Held-out scenario seed").pack(side="left")
        self.seed_entry = ttk.Entry(config, width=12, textvariable=self.seed)
        self.seed_entry.pack(side="left", padx=8)
        self.reset_button = ttk.Button(config, text="Load scenario", command=self.reset)
        self.reset_button.pack(side="left")
        self.screen = ttk.Label(panel, anchor="center")
        self.screen.pack(fill="x", pady=12)
        ttk.Label(panel, text="Instruction to test (you can rephrase this turn)").pack(anchor="w")
        self.input = ttk.Entry(panel, textvariable=self.command)
        self.input.pack(fill="x", pady=(4, 8))
        controls = ttk.Frame(panel)
        controls.pack(fill="x")
        self.step_button = ttk.Button(controls, text="Run one action", command=self.step)
        self.step_button.pack(side="left")
        self.run_button = ttk.Button(controls, text="Run scenario", command=self.run)
        self.run_button.pack(side="left", padx=8)
        ttk.Label(panel, textvariable=self.status, wraplength=600).pack(anchor="w", pady=8)
        self.log = tk.Text(panel, height=6, wrap="word", state="disabled")
        self.log.pack(fill="both", expand=True)
        self.reset()
        self.status.set("Loading the DeskForge base and reward adapter…")
        self.background(load_policy, self.ready)

    def ready(self, policy):
        self.policy = policy
        self.status.set("Model ready. All actions run inside this simulated desktop.")

    def enable(self, busy=False):
        busy = busy or self.running
        allow_actions = not busy and self.policy is not None and not self.desktop.outcome
        for widget in (self.step_button, self.run_button, self.input):
            widget.configure(state="normal" if allow_actions else "disabled")
        for widget in (self.reset_button, self.seed_entry):
            widget.configure(state="disabled" if busy else "normal")

    def background(self, work, finish):
        future = Future()

        def run():
            try:
                future.set_result(work())
            except Exception as error:
                future.set_exception(error)

        def check():
            if not future.done():
                self.root.after(75, check)
                return
            try:
                finish(future.result())
            except Exception as error:
                self.running = False
                self.status.set(f"{type(error).__name__}: {error}")
                traceback.print_exc()
            self.enable()

        self.enable(busy=True)
        Thread(target=run, daemon=True).start()
        self.root.after(75, check)

    def reset(self):
        try:
            seed = int(self.seed.get())
        except ValueError:
            self.status.set("Enter a whole-number scenario seed.")
            return
        self.desktop = self.env.Desktop(seed, "test")
        self.log.configure(state="normal")
        self.log.delete("1.0", "end")
        self.log.configure(state="disabled")
        self.render()
        self.status.set(f"Scenario {seed} · {self.desktop.family} · I refreshes · J stops")
        self.enable()

    def render(self, update_instruction=True):
        desktop = self.desktop
        if desktop.outcome == "completed":
            desktop = copy(desktop)
            desktop.index -= 1
            desktop.fault_at = -1
        if update_instruction:
            self.command.set(desktop.turns[desktop.index][0])
        image, _ = desktop.view()
        self.photo = ImageTk.PhotoImage(image)
        self.screen.configure(image=self.photo)

    def run(self):
        self.running = True
        self.step()

    def step(self):
        desktop = self.desktop
        instruction = self.command.get().strip()
        if not instruction:
            self.running = False
            self.status.set("Enter an instruction for this turn.")
            return
        image, prompt = desktop.view()
        original = desktop.turns[desktop.index][0]
        prefix, separator, suffix = prompt.partition(f"User now: {original} Choose the letter")
        if not separator:
            raise ValueError("The archived simulator prompt has an unexpected format.")
        prompt = f"{prefix}User now: {instruction} Choose the letter{suffix}"
        turn = desktop.index
        started = perf_counter()
        self.status.set("Selecting an action…")

        def finish(action):
            label = (
                desktop.buttons()[action].label if action < self.env.REFRESH
                else {self.env.REFRESH: "Refresh", self.env.STOP: "Stop"}[action]
            )
            reward = desktop.step(action)
            result = desktop.outcome or desktop.last
            entry = f"{self.env.LETTERS[action]} · {label} · {result} · {reward:+g} reward"
            self.log.configure(state="normal")
            self.log.insert("end", f"{desktop.steps}. {entry}\n")
            self.log.see("end")
            self.log.configure(state="disabled")
            self.status.set(f"{entry} · {perf_counter() - started:.1f}s")
            self.render(update_instruction=not desktop.outcome and desktop.index != turn)
            if desktop.outcome:
                self.running = False
            elif self.running:
                self.root.after_idle(self.step)

        self.background(lambda: self.policy.select(image, prompt), finish)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=OUTPUT / "deskforge-base")
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--smoke", action="store_true", help="Load and run one held-out episode in the console.")
    args = parser.parse_args()
    env = open_run(args.run)

    def load():
        policy = Policy(args.base, args.run / "reward", env.LETTERS)
        probe = env.Desktop(0, "test")
        action = policy.select(*probe.view())
        probe.step(action)
        print(f"Inference verified: scenario 0 selected {env.LETTERS[action]} ({probe.outcome or probe.last})",
              flush=True)
        return policy

    if args.smoke:
        policy = load()
        episode = env.Desktop(0, "test")
        while not episode.outcome:
            action = policy.select(*episode.view())
            reward = episode.step(action)
            print(env.LETTERS[action], reward, episode.outcome or episode.last, flush=True)
        return

    root = tk.Tk()
    Preview(root, env, load)
    root.mainloop()


if __name__ == "__main__":
    main()
