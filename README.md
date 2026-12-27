# AakashDive (`skydive-local`)

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/Platform-Windows_10%2F11-0078D6.svg)](#requirements)
[![Python](https://img.shields.io/badge/Python-3.13-3776AB.svg)](#quick-start)

**AakashDive** is a real-time, voice- and text-driven Windows desktop Computer-Use Agent (CUA) engineered to run on consumer **6 GB VRAM GPUs** as well as optional cloud endpoints.

It combines deterministic Tier-0 desktop fast paths, DPI-aware screen perception and Windows UI Automation (UIA), local and cloud multimodal models, résumé-assisted form filling, and safety-gated Win32 actuation behind an always-available floating HUD.

> For a deep dive into the pipeline, wire protocol, and internals, see [System Architecture](docs/ARCHITECTURE.md).

---

## Key Capabilities

- **Four swappable operating modes**:
  - **Mistral Realtime CUA** (`--mistral-realtime`) — Cloud VLM (`mistral-5-flash`) with streaming RIL actions, adaptive JPEG quality, and optional Voxtral Realtime 3 speech-to-text / TTS.
  - **DeskForge 4B Grounder** (`--deskforge`) — Local 4B visual grounder with zero-UIA capture, AST-parsed actions (no `eval`), and dual-frame completion verification.
  - **Local 9B CUA** (`--local-cua`) — Local Qwen3.5-9B inference over a managed loopback `llama-server` with dynamic GBNF grammar constraints.
  - **Rules Legacy / Live** (default) — Deterministic Windows planners, conversational list editing, and optional trained local navigation adapters.
- **Zero-VRAM-reload cloud escalation** — Optionally escalates complex, creative, or stuck local turns to cloud reasoning without unloading local GPU weights.
- **Tier-0 deterministic fast paths** — Instant browser, window, media, clipboard copy/paste (with secret redaction), context-aware/continuous scrolling, and `"keep scrolling down till you see <text>"` visible-text matching with zero LLM latency.
- **Résumé-assisted forms & drafting** — Attach a local text PDF, DOCX, TXT, or Markdown résumé to fill supported blank form fields on the visible page with focus rechecks and read-back verification, or draft a cover letter in an editable review window. Navigation and submission are blocked in résumé mode.
- **Multi-turn dictation & composition continuity** — Draft, append, rewrite, undo, and read back emails, messages, and form answers with mandatory send confirmation.
- **Safety guardrails & session HUD** — Risky-action gating, user-takeover detection, foreground-drift checks, live Mistral API session cost tracking, and one-click session reset.

---

## Requirements

- **OS:** Windows 10 or Windows 11 (64-bit, unlocked interactive desktop)
- **Python:** 64-bit Python 3.13 with Tk (`tkinter`) and [`uv`](https://docs.astral.sh/uv/)
- **Browser:** Google Chrome or Microsoft Edge (for browser automation and benchmarks)
- **Optional local GPU:** NVIDIA GPU with recent drivers (designed for 6 GB+ VRAM laptops) for local 4B/9B models
- **Optional cloud API:** A Mistral API key (`MISTRAL_API_KEY`) for Mistral Realtime CUA, Voxtral speech, cloud escalation, or cloud cover-letter drafting

---

## Quick Start

1. **Create a virtual environment and install dependencies** from the repository root:

   ```powershell
   uv venv --python 3.13
   uv pip install --python .\.venv\Scripts\python.exe -r requirements.txt
   ```

2. **Prepare local speech assets** (optional if you only use typed commands or cloud speech):

   ```powershell
   .\.venv\Scripts\python.exe -X utf8 -B -m tools.prepare_assets
   ```

3. **Configure optional cloud credentials**:

   Copy [`.env.example`](.env.example) to `.env` (git-ignored) and set your key:

   ```dotenv
   MISTRAL_API_KEY=your_key_here
   ```

   Never commit `.env` or API keys.

---

## Usage & Launchers

Launch directly from the repository root with the `.cmd` wrappers or Python module commands:

| Launcher | CLI Equivalent | Mode |
| :--- | :--- | :--- |
| `Start AakashDive Mistral Realtime.cmd` | `python -X utf8 -m app.desktop_operator --mistral-realtime --endpoint-frames 24` | Cloud CUA + Voxtral Realtime 3 |
| `Start AakashDive DeskForge 4B.cmd` | `python -X utf8 -m app.desktop_operator --deskforge --endpoint-frames 24` | Local DeskForge 4B grounder |
| `Start AakashDive Local 9B.cmd` | `python -X utf8 -m app.desktop_operator --local-cua --endpoint-frames 24` | Local Qwen3.5-9B CUA |
| `Start AakashDive Live.cmd` | `python -X utf8 -m app.desktop_operator --endpoint-frames 24` | Live voice + floating activity HUD |
| `Start AakashDive.cmd` | Browser workspace launcher | Dedicated Chrome/Edge workspace |

### Global Hotkeys

- **`Ctrl+E`** — Globally stop and exit the operator immediately.
- **`F8`** — Pause or resume voice listening from any focused window.

### Résumé-Assisted Forms & Drafting

Pass a local résumé file (text PDF, DOCX, UTF-8 TXT, or Markdown) using any of these options (checked in order):

1. CLI flag: `--resume "D:\path\to\resume.pdf"`
2. Environment variable: `AAKASHDIVE_RESUME`
3. Local git-ignored file: `runs/resume.path` (containing one absolute file path)

File attachments default to **local-only access**. The operator prompts before granting cloud access for the session (or pass `--resume-cloud` to opt in on launch).

- Say **"Fill this application form using my résumé"** to fill supported blank text fields on the visible page. Review and advance pages manually.
- Say **"Draft a cover letter using the attached PDF"** to generate a reviewable draft (requires cloud permission; nothing is auto-inserted or submitted).

To keep full capture dimensions instead of adaptive downscaling for routine actions, set `DESKFORGE_FULL_DETAIL=1` or `MISTRAL_FULL_DETAIL=1` before launching.

---

## Project Structure

```text
.
├── app/                # Core Windows desktop operator, perception, actuator, voice, CUA loop, résumé context
├── backends/           # Model backends (Mistral Realtime CUA, DeskForge 4B, Local 9B CUA)
├── tools/              # Offline utilities, asset setup, and evaluation benchmarks
├── tests/              # Unit and regression test suite
├── training/           # Dataset preparation, 9B/4B training scripts, and evaluation launchers
├── docs/               # System architecture, benchmarks, strategy notes, and experiment results
├── cua_protocol.py     # Shared RIL v1 wire protocol, observations, actions, and risk checks
├── decision.py         # Shared decision / confirmation primitives
├── form_policy.py      # Shared form-filling policy helpers
├── promotion_gates.py  # Evaluation and stopping-behavior promotion gates
└── windows_vision.py   # Optional local visual verification backend
```

---

## Testing & Benchmarks

Run the unit test suite from the repository root:

```powershell
.\.venv\Scripts\python.exe -X utf8 -B -m unittest discover -s tests -t .
```

Run offline and synthetic benchmarks:

- **DeskForge local resolution & latency check** (no mouse control):
  ```powershell
  .\.venv\Scripts\python.exe -m tools.bench_deskforge
  ```
- **Application form-filling benchmark** (see [docs/application-benchmark.md](docs/application-benchmark.md)):
  ```powershell
  .\.venv\Scripts\python.exe -m tools.bench_application deskforge path\to\resume.pdf path\to\answers.json
  ```
- **Navigation & voice evaluations**:
  - `python -m tools.navigation_eval`
  - `Run AakashDive Voice Eval.cmd` (see [VOICE_EVAL.md](VOICE_EVAL.md))

---

## Documentation

- [System Architecture & Technical Reference](docs/ARCHITECTURE.md)
- [Application Form Benchmark](docs/application-benchmark.md)
- [Implementation Status & Results](docs/STATUS.md)
- [Speech & Vision Benchmark](BENCHMARK.md)
- [Voice Evaluation Guide](VOICE_EVAL.md)
- [Training Recipes & Scripts](training/README.md)

---

## Privacy & Safety

- **Local-first by default:** Local speech, local models, and local résumé parsing keep data on your machine unless you explicitly enable cloud features.
- **Explicit cloud opt-in:** Cloud planning, Voxtral speech streaming, and cloud résumé drafting require a configured API key and explicit enablement. Data already transmitted to a cloud API cannot be recalled.
- **No unattended submission:** Risky actions (sending messages, submitting forms, deleting files, password fields) are blocked or gated behind explicit confirmation. Always pause listening (`F8`) when not giving commands.

---

## License

Copyright 2026 Aakash Sharma.

Licensed under the **Apache License, Version 2.0** — see [LICENSE](LICENSE) and [NOTICE](NOTICE) for details.

Third-party runtimes, models, and Python dependencies (including `llama.cpp`, Ollama, Qwen/DeskForge weights, Sherpa-ONNX/Zipformer, Faster-Whisper, Moonshine, Mistral API, and packages in [`requirements.txt`](requirements.txt)) remain governed by their respective upstream licenses.
