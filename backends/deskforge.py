"""DeskForge v1.1 backend. Parse a single action as data, never execute generated code."""
from __future__ import annotations

import ast
import base64
import inspect
import io
import os
from pathlib import Path
import re
import time
from typing import Dict, List, Optional, Tuple

from PIL import Image

from backends.local_9b_cua import Local9BPolicy, estimate_visual_tokens
from cua_protocol import AgentAction, parse_ril_subaction

ASSETS = Path(__file__).resolve().parents[1] / "assets"
MODEL = ASSETS / "DeskForge-Qwen3.5-4B-Q4_K_M.gguf"
VISION = ASSETS / "mmproj-DeskForge-Qwen3.5-4B-F16.gguf"
PROMPT = ASSETS / "deskforge-system.txt"

_THINK_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
_FENCE_RE = re.compile(r"```(?:python|py)?\s*(.*?)```", re.IGNORECASE | re.DOTALL)
_ACTION_PREFIXES = ("pyautogui.", "computer.", "time.sleep(")

_VERIFIER_SYSTEM_PROMPT = (
    "You are a strict desktop UI task completion verifier. "
    "You see two screenshots: Image 1 is BEFORE the latest action, Image 2 is AFTER the latest action. "
    "Answer YES if and only if Image 2 clearly shows that the user's goal is now completed. "
    "Answer NO if the goal is NOT yet completed, if only an intermediate step happened "
    "(such as focusing a search box without typing, opening a submenu, or clicking the wrong control), "
    "or if nothing relevant changed. Reply with ONLY YES or NO."
)
_YES_NO_GBNF = 'root ::= "YES" | "NO"\n'


DEFAULT_MAX_TOKENS = 512


def _default_max_tokens() -> int:
    raw = os.getenv("DESKFORGE_MAX_TOKENS", "").strip()
    if raw:
        try:
            val = int(raw)
            if val > 0:
                return val
        except ValueError:
            pass
    return DEFAULT_MAX_TOKENS


def _resize_frame_jpeg_b64(frame, size: Tuple[int, int] = (768, 448), quality: int = 82) -> Optional[str]:
    jpeg_b64 = getattr(frame, "jpeg_b64", "") if frame is not None else ""
    if not jpeg_b64:
        return None
    try:
        raw = base64.b64decode(jpeg_b64)
        with Image.open(io.BytesIO(raw)) as im:
            rgb = im.convert("RGB")
            if rgb.size != size:
                rgb = rgb.resize(size, Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=int(quality), subsampling=0, optimize=False)
            return base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception:
        return None

_KEY_ALIASES: Dict[str, str] = {
    "return": "return",
    "enter": "enter",
    "win": "win",
    "winleft": "win",
    "winright": "win",
    "super": "win",
    "command": "win",
    "meta": "win",
    "os": "win",
    "ctrl": "ctrl",
    "control": "ctrl",
    "ctrlleft": "ctrl",
    "ctrlright": "ctrl",
    "alt": "alt",
    "altleft": "alt",
    "altright": "alt",
    "option": "alt",
    "shift": "shift",
    "shiftleft": "shift",
    "shiftright": "shift",
    "pgup": "pageup",
    "page_up": "pageup",
    "pageup": "pageup",
    "pgdn": "pagedown",
    "page_down": "pagedown",
    "pagedown": "pagedown",
    "esc": "escape",
    "escape": "escape",
    "del": "delete",
    "delete": "delete",
    "ins": "insert",
    "insert": "insert",
    "prtsc": "printscreen",
    "prtscr": "printscreen",
    "print_screen": "printscreen",
    "printscreen": "printscreen",
    "caps_lock": "capslock",
    "capslock": "capslock",
    "num_lock": "numlock",
    "numlock": "numlock",
    "scroll_lock": "scrolllock",
    "scrolllock": "scrolllock",
    "back_space": "backspace",
    "arrowup": "up",
    "arrowdown": "down",
    "arrowleft": "left",
    "arrowright": "right",
    " ": "space",
    "+": "plus",
    "-": "minus",
    "=": "equal",
    ",": "comma",
    ".": "period",
    "/": "slash",
    ";": "semicolon",
    "'": "quote",
    "[": "bracketleft",
    "]": "bracketright",
    "\\": "backslash",
    "`": "grave",
}


def _normalize_key(raw_key: object) -> str:
    if not isinstance(raw_key, str):
        raise ValueError(f"Invalid key name: {raw_key!r}")
    if raw_key == " ":
        return "space"
    key = raw_key.strip().lower()
    if not key:
        raise ValueError("Empty key name")
    if key in _KEY_ALIASES:
        return _KEY_ALIASES[key]
    if re.fullmatch(r"[a-z0-9_]+", key):
        return key
    raise ValueError(f"Unsupported key name: {raw_key!r}")


def _sanitize_output(text: str) -> str:
    if not isinstance(text, str):
        raise ValueError("Expected text action")
    cleaned = _THINK_RE.sub("", text).strip()
    fence = _FENCE_RE.search(cleaned)
    if fence:
        cleaned = fence.group(1).strip()
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    if not lines:
        raise ValueError("Empty DeskForge action")
    chosen = lines[0]
    if len(lines) > 1:
        for ln in lines:
            if ln.startswith(_ACTION_PREFIXES):
                chosen = ln
                break
    # Strip a single trailing semicolon when doing so yields a valid expression;
    # multi-statement `a(); b()` still fails `ast.parse(..., mode="eval")`.
    if chosen.endswith(";"):
        trimmed = chosen[:-1].strip()
        try:
            ast.parse(trimmed, mode="eval")
            chosen = trimmed
        except SyntaxError:
            pass
    if not chosen:
        raise ValueError("Empty DeskForge action")
    return chosen


def _dummy_jpeg_b64(size: Tuple[int, int] = (32, 32)) -> str:
    buf = io.BytesIO()
    Image.new("RGB", size, (128, 128, 128)).save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _clamp_frac(v: float) -> float:
    return max(0.0, min(1.0, float(v)))


def _check_frac(v: object) -> float:
    if type(v) not in (int, float) or not (0 <= v <= 1):
        raise ValueError("Invalid screen fraction")
    return float(v)


def _clamp_scroll_clicks(raw_clicks: object) -> int:
    if type(raw_clicks) not in (int, float):
        raise ValueError(f"Invalid scroll clicks: {raw_clicks!r}")
    val = float(raw_clicks)
    if val == 0.0:
        raise ValueError("Scroll clicks must be non-zero")
    rounded = int(round(val))
    if rounded == 0:
        rounded = 1 if val > 0 else -1
    return max(-20, min(20, rounded))


def decode(text: str, cursor: Tuple[int, int]) -> AgentAction:
    sanitized = _sanitize_output(text)
    call = ast.parse(sanitized, mode="eval").body
    if (
        not isinstance(call, ast.Call)
        or not isinstance(call.func, ast.Attribute)
        or not isinstance(call.func.value, ast.Name)
    ):
        raise ValueError("Expected one DeskForge action")
    name = call.func.value.id + "." + call.func.attr

    def _eval_args_kw():
        kw = {i.arg: ast.literal_eval(i.value) for i in call.keywords}
        if None in kw or len(kw) != len(call.keywords):
            raise ValueError("Invalid arguments")
        pos = tuple(ast.literal_eval(a) for a in call.args)
        return pos, kw

    def _bind(*params: inspect.Parameter):
        sig = inspect.Signature(list(params))
        pos, kw = _eval_args_kw()
        bound = sig.bind(*pos, **kw)
        bound.apply_defaults()
        return bound.arguments

    def _pk(k: str, default=inspect.Parameter.empty) -> inspect.Parameter:
        return inspect.Parameter(k, inspect.Parameter.POSITIONAL_OR_KEYWORD, default=default)

    point = {
        "pyautogui.click": "click",
        "pyautogui.doubleClick": "double",
        "pyautogui.rightClick": "right",
        "pyautogui.middleClick": "middle",
        "computer.tripleClick": "triple",
        "pyautogui.tripleClick": "triple",
        "pyautogui.moveTo": "move",
        "pyautogui.dragTo": "drag",
    }
    if name in point:
        op = point[name]
        if op == "drag":
            bound = _bind(_pk("x"), _pk("y"), _pk("button", "left"), _pk("duration", None))
            button = bound["button"]
            if button != "left":
                raise ValueError(f"Unsupported drag button: {button!r}")
            fx = _check_frac(bound["x"])
            fy = _check_frac(bound["y"])
            return AgentAction(
                "drag",
                x=int(cursor[0]),
                y=int(cursor[1]),
                x2=round(fx * 1000),
                y2=round(fy * 1000),
                fx2=fx,
                fy2=fy,
            )
        bound = _bind(_pk("x"), _pk("y"))
        fx = _check_frac(bound["x"])
        fy = _check_frac(bound["y"])
        return AgentAction(op, x=round(fx * 1000), y=round(fy * 1000), fx=fx, fy=fy)

    if name in ("computer.wait", "pyautogui.sleep", "time.sleep"):
        pos, kw = _eval_args_kw()
        if "duration" in kw and "seconds" in kw:
            raise ValueError("Specify only one of duration or seconds")
        if pos:
            if len(pos) > 1 or kw:
                raise ValueError("Invalid wait arguments")
            dur = pos[0]
        elif "seconds" in kw:
            if set(kw.keys()) != {"seconds"}:
                raise ValueError("Invalid wait arguments")
            dur = kw["seconds"]
        elif "duration" in kw:
            if set(kw.keys()) != {"duration"}:
                raise ValueError("Invalid wait arguments")
            dur = kw["duration"]
        elif kw:
            raise ValueError("Invalid wait arguments")
        else:
            dur = None
        if dur is None:
            return AgentAction("wait", ms=500)
        if type(dur) not in (int, float) or dur < 0:
            raise ValueError(f"Invalid wait duration: {dur!r}")
        ms = max(50, min(2000, int(round(float(dur) * 1000))))
        return AgentAction("wait", ms=ms)

    if name == "computer.terminate":
        bound = _bind(_pk("status", "success"))
        status = str(bound["status"]).strip().lower()
        if status == "success":
            return AgentAction("done")
        if status in ("fail", "failure", "infeasible"):
            return AgentAction("ask", text=f"DeskForge reported task {status}.")
        return AgentAction("ask", text="DeskForge could not complete this step.")

    if name == "pyautogui.write":
        bound = _bind(_pk("message"), _pk("interval", None))
        value = bound["message"]
        if isinstance(value, str) and value and all(ch.isprintable() or ch in "\n\t" for ch in value):
            return AgentAction("type", text=value)
        raise ValueError("Invalid write message")

    if name in ("pyautogui.scroll", "pyautogui.hscroll"):
        op = "hscroll" if name.endswith(".hscroll") else "scroll"
        bound = _bind(_pk("clicks"), _pk("x", None), _pk("y", None))
        dy = _clamp_scroll_clicks(bound["clicks"])
        raw_x, raw_y = bound["x"], bound["y"]
        if raw_x is not None and raw_y is not None:
            fx = _check_frac(raw_x)
            fy = _check_frac(raw_y)
            return AgentAction(op, x=round(fx * 1000), y=round(fy * 1000), dy=dy, fx=fx, fy=fy)
        return AgentAction(op, x=int(cursor[0]), y=int(cursor[1]), dy=dy)

    if name == "pyautogui.press":
        bound = _bind(_pk("key"), _pk("presses", 1), _pk("interval", None))
        norm = _normalize_key(bound["key"])
        return parse_ril_subaction(f"key!{norm}")

    if name == "pyautogui.hotkey":
        pos, kw = _eval_args_kw()
        if kw:
            if set(kw.keys()) != {"keys"} or pos:
                raise ValueError("Invalid hotkey arguments")
            raw_keys = kw["keys"]
        elif len(pos) == 1 and isinstance(pos[0], (list, tuple)):
            raw_keys = pos[0]
        else:
            raw_keys = pos
        if not isinstance(raw_keys, (list, tuple)) or not (1 <= len(raw_keys) <= 4):
            raise ValueError("Invalid hotkey key list")
        norm_keys = [_normalize_key(k) for k in raw_keys]
        if len(set(norm_keys)) != len(norm_keys):
            raise ValueError("Duplicate key in hotkey")
        return parse_ril_subaction("key!" + "+".join(norm_keys))

    raise ValueError(f"Unsupported DeskForge action: {name}")


class DeskForgePolicy(Local9BPolicy):
    supports_completion_verifier = True

    def __init__(
        self,
        *,
        worker_factory=None,
        vram_probe=None,
        no_mmproj_offload: Optional[bool] = None,
    ) -> None:
        for file in (MODEL, VISION, PROMPT):
            if not file.is_file():
                raise FileNotFoundError(f"Missing DeskForge asset {file.name}")
        super().__init__(
            model_path=MODEL,
            mmproj_path=VISION,
            no_mmproj_offload=no_mmproj_offload,
            context=4096,
            kv_cache="q8_0",
            cache_ram=512,
            batch_size=2048,
            ubatch_size=1024,
            image_min_tokens=256,
            image_max_tokens=1344,
            mtmd_batch_max_tokens=1344,
            jinja=True,
            max_tokens=_default_max_tokens(),
            timeout=60,
            include_ui=False,
            worker_factory=worker_factory,
            vram_probe=vram_probe,
        )
        self.lora_path = None
        self.prompt = PROMPT.read_text(encoding="utf8")
        self.history: List[str] = []
        self._step_raw: Dict[int, str] = {}
        self.last_verify_stats: Dict[str, object] = {}

    def _worker_kwargs(self) -> Dict[str, object]:
        if self.no_mmproj_offload:
            self.batch_size = 1024
            self.ubatch_size = 512
            self.image_max_tokens = 640
            self.mtmd_batch_max_tokens = 640
        else:
            self.batch_size = 2048
            self.ubatch_size = 1024
            self.image_max_tokens = 1344
            self.mtmd_batch_max_tokens = 1344
        return super()._worker_kwargs()

    def _cache_prompt_enabled(self) -> bool:
        return os.getenv("DESKFORGE_CACHE_PROMPT", "").strip() == "1"

    def _warm_client(self, client, stop) -> None:
        dummy = _dummy_jpeg_b64((32, 32))
        req = self.request("Ready", dummy, mime_type="image/jpeg")
        req["max_tokens"] = 1
        client.stream(req, stop=stop, timeout=60, cache_prompt=self._cache_prompt_enabled())

    def _sync_history(self, obs) -> List[str]:
        """Build receipt-aware history lines without falsely recording failed/blocked actions."""
        if obs is None:
            return list(self.history[-8:])
        obs_hist = getattr(obs, "history", ()) or ()
        if not obs_hist:
            return list(self.history[-8:])
        lines: List[str] = []
        for item in obs_hist[-8:]:
            raw = self._step_raw.get(item.step) or item.ril
            status = (item.status or "").strip().lower()
            if status in ("unchanged", "no_change"):
                lines.append(raw + " # no effect")
            elif status == "blocked":
                lines.append(raw + " # blocked")
            elif status == "failed":
                lines.append(raw + " # failed")
            else:
                lines.append(raw)
        return lines

    def _format_state_header(self, obs) -> str:
        if obs is None:
            return ""
        hints: List[str] = []
        for h in getattr(obs, "memory_hints", ()) or ():
            text = " ".join(str(h).split())
            if text:
                hints.append(text)
        recovery = " ".join(str(getattr(obs, "recovery_hint", "") or "").split())
        if recovery:
            hints.append(recovery)
        if not hints:
            return ""
        return "Context: " + " | ".join(hints)

    def request(
        self,
        task: str,
        image: Optional[str],
        *,
        obs=None,
        mime_type: str = "image/jpeg",
        repair_note: str = "",
    ) -> Dict[str, object]:
        content: List[Dict[str, object]] = []
        if image:
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:{mime_type};base64,{image}"},
            })
        hist_lines = [] if getattr(obs, "resume_context", "") and not obs.history else self._sync_history(obs)
        previous = "\n".join(hist_lines) or "(none -- this is the first step)"
        state_block = self._format_state_header(obs)
        text_parts = [f"Task: {task}"]
        if getattr(obs, "resume_context", ""):
            text_parts.append(obs.resume_context)
        if state_block:
            text_parts.append(state_block)
        text_parts.append(f"Actions already taken:\n{previous}")
        if repair_note:
            text_parts.append(repair_note)
        text_parts.append("Next action:")
        content.append({"type": "text", "text": "\n\n".join(text_parts)})
        return {
            "messages": [
                {"role": "system", "content": self.prompt},
                {"role": "user", "content": content},
            ],
            "temperature": 0,
            "max_tokens": self.max_tokens if image else 1,
            "chat_template_kwargs": {"enable_thinking": False},
        }

    def decide(self, obs, stop, on_action=None):
        if not obs.frame or not obs.frame.jpeg_b64:
            raise ValueError("DeskForge requires a screenshot")
        if obs.step == 1:
            self.history.clear()
            self._step_raw.clear()
        self.warm(stop)
        mime = getattr(obs.frame, "mime_type", None) or "image/jpeg"
        cache_prompt = self._cache_prompt_enabled()
        started = time.monotonic()
        repair_note = ""
        last_err: Optional[Exception] = None
        raw = ""
        action = None
        ttft_ms = None
        usage = None
        retried = False
        truncated = False
        req_max_tokens = self.max_tokens

        for attempt in range(2):
            if stop.is_set() or self._shutdown.is_set():
                raise RuntimeError("Cancelled")
            req = self.request(
                obs.goal,
                obs.frame.jpeg_b64,
                obs=obs,
                mime_type=mime,
                repair_note=repair_note,
            )
            req["max_tokens"] = int(req_max_tokens)
            response = self._client.stream(
                req,
                stop=stop,
                timeout=self.timeout,
                cache_prompt=cache_prompt,
            )
            if stop.is_set() or self._shutdown.is_set():
                raise RuntimeError("Cancelled")
            ttft_ms = response.get("ttft_ms")
            usage = response.get("usage")
            raw = (response.get("content") or "").strip()
            if response.get("finish_reason") == "length":
                last_err = ValueError("Truncated DeskForge action")
                if attempt == 0:
                    retried = True
                    req_max_tokens = max(self.max_tokens, min(1024, self.max_tokens * 2))
                    repair_note = "Reply with ONE short single-line pyautogui or computer call only."
                    continue
                try:
                    action = decode(raw, obs.cursor_norm)
                    break
                except (SyntaxError, TypeError, ValueError):
                    truncated = True
                    action = AgentAction(
                        "ask",
                        text="DeskForge action was truncated before finishing. Try a shorter request or enable cloud escalation.",
                    )
                    break
            try:
                action = decode(raw, obs.cursor_norm)
                break
            except (SyntaxError, TypeError, ValueError) as exc:
                last_err = exc
                if attempt == 0:
                    retried = True
                    repair_note = "Previous output was invalid. Reply with ONE valid pyautogui/computer call and nothing else."
                    continue
                raise

        if action is None:
            raise last_err or ValueError("Invalid DeskForge action")

        image_size = (obs.frame.width, obs.frame.height)
        visual_tokens = estimate_visual_tokens(obs.frame, factor=32)
        total_ms = round(1000 * (time.monotonic() - started))
        self.last_stats = {
            "backend": "deskforge",
            "model": self.model_path.name,
            "multimodal": True,
            "no_mmproj_offload": self.no_mmproj_offload,
            "raw_action": raw,
            "ttft_ms": ttft_ms if ttft_ms is not None else total_ms,
            "total_ms": total_ms,
            "usage": usage,
            "image_size": image_size,
            "visual_tokens": visual_tokens,
            "retried": retried,
            "truncated": truncated,
        }
        # Only record step history once dispatched without raising; actual outcome is synced from obs.history next turn.
        sanitized_raw = "" if truncated else _sanitize_output(raw)
        if on_action:
            on_action(action)
        if not truncated and sanitized_raw:
            self._step_raw[obs.step] = sanitized_raw
            self.history.append(sanitized_raw)
        return [action]

    def verify_done(self, obs_before, obs_after, action, delta, stop) -> bool:
        """Dual-frame (before + after) visual completion verifier using the loaded VLM.

        Decouples goal-completion judgment from DeskForge's single-step grounding prompt
        so the model can reliably stop after a completed click/navigation/search without
        emitting redundant follow-up clicks. Fails closed (returns False) on any error.
        """
        if stop is not None and (stop.is_set() or self._shutdown.is_set()):
            return False
        if self._client is None:
            return False
        before_frame = getattr(obs_before, "frame", None)
        after_frame = getattr(obs_after, "frame", None)
        if before_frame is None or after_frame is None:
            return False
        verify_size = (512, 288) if self.no_mmproj_offload else (768, 448)
        b_b64 = _resize_frame_jpeg_b64(before_frame, size=verify_size)
        a_b64 = _resize_frame_jpeg_b64(after_frame, size=verify_size)
        if not b_b64 or not a_b64:
            return False

        step_num = getattr(obs_before, "step", 0)
        act_str = self._step_raw.get(step_num) or getattr(action, "raw", "") or getattr(action, "op", "")
        before_title = (getattr(delta, "before_title", "") if delta is not None else "") or getattr(obs_before, "window_title", "")
        after_title = (getattr(delta, "after_title", "") if delta is not None else "") or getattr(obs_after, "window_title", "")
        title_line = ""
        if before_title or after_title:
            title_line = f"Window title: '{before_title}' -> '{after_title}'\n"
        text = (
            f"User goal: {obs_before.goal}\n"
            f"Latest action executed: {act_str}\n"
            f"{title_line}"
            "Image 1 is BEFORE the action. Image 2 is AFTER the action.\n"
            "Is the user's goal already completely finished in Image 2? Reply ONLY YES or NO."
        )
        req = {
            "messages": [
                {"role": "system", "content": _VERIFIER_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b_b64}"}},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{a_b64}"}},
                        {"type": "text", "text": text},
                    ],
                },
            ],
            "temperature": 0,
            "max_tokens": 2,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        started = time.monotonic()
        try:
            resp = self._client.stream(
                req,
                stop=stop,
                timeout=min(self.timeout, 20),
                grammar=_YES_NO_GBNF,
                cache_prompt=False,
            )
        except Exception:
            return False
        if stop is not None and (stop.is_set() or self._shutdown.is_set()):
            return False
        verdict = (resp.get("content") or "").strip().upper()
        self.last_verify_stats = {
            "verdict": verdict,
            "total_ms": round(1000 * (time.monotonic() - started)),
            "verify_size": verify_size,
            "step": step_num,
        }
        return verdict == "YES"
