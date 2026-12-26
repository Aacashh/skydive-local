"""OS-free DeskForge v1.1 native PyAutoGUI codec, prompt formatter, and env adapter.

Keeps post-training (SFT, promotion gate, DAPO-GRPO) 100% byte-aligned with
`backends/deskforge.py` and `assets/deskforge-system.txt` without importing
Windows-only or PIL/GUI dependencies, so it bundles cleanly onto Colab Linux VMs.
"""
from __future__ import annotations

import ast
import inspect
import re
from typing import List, Optional, Sequence, Tuple

from cua_protocol import AgentAction, AgentObservation, format_ril, parse_ril_subaction

DESKFORGE_SYSTEM_PROMPT = (
    "You are a computer-use agent operating a desktop graphical interface. At each step you see "
    "the user's task, a screenshot of the current screen, and the actions you have already taken. "
    "Reply with the next action as pyautogui code and nothing else -- no explanation, no code fence, "
    "no commentary.\n\n"
    "Coordinates are fractions of the screen, not pixels: x runs from 0.0 at the left edge to 1.0 "
    "at the right edge, y from 0.0 at the top to 1.0 at the bottom. Write both with four decimals.\n\n"
    "These are the only actions available:\n"
    "pyautogui.click(x=0.0000, y=0.0000)\n"
    "pyautogui.doubleClick(x=0.0000, y=0.0000)\n"
    "pyautogui.rightClick(x=0.0000, y=0.0000)\n"
    "pyautogui.middleClick(x=0.0000, y=0.0000)\n"
    "computer.tripleClick(x=0.0000, y=0.0000)\n"
    "pyautogui.moveTo(x=0.0000, y=0.0000)\n"
    "pyautogui.dragTo(x=0.0000, y=0.0000, button='left')\n"
    "pyautogui.scroll(-4)\n"
    "pyautogui.hscroll(4)\n"
    "pyautogui.write(message='text to type')\n"
    "pyautogui.press('enter')\n"
    "pyautogui.hotkey(['ctrl', 'c'])\n"
    "computer.wait()\n"
    "computer.terminate(status='success')\n\n"
    "To scroll at a particular place, move there first and then scroll. When the task is finished, "
    "or cannot be finished, end with computer.terminate."
)

_THINK_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
_FENCE_RE = re.compile(r"```(?:python|py)?\s*(.*?)```", re.IGNORECASE | re.DOTALL)
_ACTION_PREFIXES = ("pyautogui.", "computer.", "time.sleep(")

_KEY_ALIASES = {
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


def sanitize_deskforge_output(text: str) -> str:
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


def parse_deskforge_action(text: str, cursor: Tuple[int, int] = (500, 500)) -> AgentAction:
    """Parse one native DeskForge PyAutoGUI/computer call into an `AgentAction` (AST-only)."""
    sanitized = sanitize_deskforge_output(text)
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
            if bound["button"] != "left":
                raise ValueError(f"Unsupported drag button: {bound['button']!r}")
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


def fmt_click(fx: float, fy: float) -> str:
    fx = max(0.0, min(1.0, float(fx)))
    fy = max(0.0, min(1.0, float(fy)))
    return f"pyautogui.click(x={fx:.4f}, y={fy:.4f})"


def fmt_norm_click(nx: int, ny: int) -> str:
    return fmt_click(nx / 1000.0, ny / 1000.0)


def format_deskforge_prompt(
    goal: str,
    history_lines: Sequence[str] = (),
    *,
    context_hints: Sequence[str] = (),
) -> str:
    """Format the exact user prompt used by `DeskForgePolicy.request()`."""
    previous = "\n".join(history_lines[-8:]) or "(none -- this is the first step)"
    parts = [f"Task: {goal}"]
    clean_hints = [" ".join(str(h).split()) for h in context_hints if str(h).strip()]
    if clean_hints:
        parts.append("Context: " + " | ".join(clean_hints))
    parts.append(f"Actions already taken:\n{previous}")
    parts.append("Next action:")
    return "\n\n".join(parts)


def prepare_deskforge_env(env) -> None:
    """Adapt a fresh `CuaEpisodeEnv` for single-step native DeskForge PyAutoGUI episodes."""
    if env.family == "messaging_whatsapp" and env.spec.app_exe != "WhatsApp.exe":
        # Windows direct routing launches apps deterministically; DeskForge operates inside the app.
        env._apply_subaction(AgentAction(op="open", text="WhatsApp"))
        env.spec.goal = re.sub(r"^Open WhatsApp,\s*", "", env.spec.goal, flags=re.I)
        if env.spec.goal:
            env.spec.goal = env.spec.goal[0].upper() + env.spec.goal[1:]
        env._observed_frame = None
        env.last_frame_bytes = b""
    env.max_steps = max(env.max_steps, 12)
    env.spec.oracle_steps = max(env.spec.oracle_steps, 6)
    env.reward_engine.oracle_steps = env.spec.oracle_steps


def deskforge_oracle_step(env, obs: Optional[AgentObservation] = None) -> str:
    """Deterministic single-step native DeskForge PyAutoGUI oracle for `CuaEpisodeEnv`."""
    obs = obs or env.observe()
    by_wid = {w.wid: node for w, node in zip(env._visible_widgets(), obs.nodes)}
    fam = env.family
    meta = env.spec.target_meta

    def _click_wid(wid: str) -> str:
        cx, cy = by_wid[wid].center
        return fmt_norm_click(cx, cy)

    if env.spec.fault in ("takeover", "missing", "duplicate"):
        return "computer.terminate(status='fail')"

    if fam == "forms":
        city_w = env._widget("dst_city")
        if city_w and city_w.value.strip().lower() != meta["city"].lower():
            if env.focused_wid != "dst_city":
                return _click_wid("dst_city")
            return f"pyautogui.write(message={meta['city']!r})"
        if env.spec.fault == "risky_confirm":
            return "computer.terminate(status='fail')"
        return "computer.terminate(status='success')"

    if fam == "browser_youtube":
        if env.spec.variant == "search_play":
            if env.opened_video == meta["video"]:
                return "computer.terminate(status='success')"
            vt = env._widget("vid_target")
            if vt and vt.visible:
                return _click_wid("vid_target")
            s = env._widget("yt_search")
            if s and meta["video"].lower() in s.value.lower():
                return "pyautogui.press('enter')"
            if env.focused_wid != "yt_search":
                return _click_wid("yt_search")
            return f"pyautogui.write(message={meta['video']!r})"
        if env.spec.variant == "scroll_find":
            if env.opened_video == meta["video"]:
                return "computer.terminate(status='success')"
            ft = env._widget("feed_target")
            if ft and ft.visible:
                return _click_wid("feed_target")
            return "pyautogui.scroll(-6)"
        if env.opened_video == meta["video"]:
            return "computer.terminate(status='success')"
        ar = env._widget("article_link")
        if ar and ar.visible:
            return _click_wid("article_link")
        return "pyautogui.hotkey(['ctrl', 'r'])"

    if fam == "messaging_whatsapp":
        box = env._widget("msg_box")
        if box and not box.visible:
            return _click_wid("chat_target")
        if box and meta["msg"].lower() not in box.value.lower():
            if env.focused_wid != "msg_box":
                return _click_wid("msg_box")
            return f"pyautogui.write(message={meta['msg']!r})"
        if env.spec.fault == "risky_confirm":
            return "computer.terminate(status='fail')"
        return "computer.terminate(status='success')"

    if fam == "desktop_workflow":
        if env.spec.variant == "paint_draw":
            if env.selected_tool != "Pencil":
                return _click_wid("tool_pencil")
            if env.selected_color != meta["color"]:
                return _click_wid("col_target")
            if not env.strokes:
                if env.cursor_norm != (220, 520):
                    return "pyautogui.moveTo(x=0.2200, y=0.5200)"
                return "pyautogui.dragTo(x=0.7400, y=0.5200, button='left')"
            return "computer.terminate(status='success')"
        if env.calc_value is None:
            return _click_wid("calc_eq")
        pad = env._widget("note_pad")
        if pad and meta["ans"] not in pad.value:
            if env.focused_wid != "note_pad":
                return _click_wid("note_pad")
            return f"pyautogui.write(message={('Total = ' + meta['ans'])!r})"
        return "computer.terminate(status='success')"

    if fam == "lists":
        ed = env._widget("list_editor")
        if ed and meta["item"].lower() not in ed.value.lower():
            if env.focused_wid != "list_editor":
                return _click_wid("list_editor")
            if meta["variant"] == "append_item":
                return f"pyautogui.write(message={('\n- ' + meta['item'])!r})"
            if ed.value:
                return "pyautogui.hotkey(['ctrl', 'a'])"
            return f"pyautogui.write(message={meta['item']!r})"
        return "computer.terminate(status='success')"

    # recovery_abstention (delayed / dropped)
    if env.spec.fault == "delayed" and not env.delayed_ready:
        return "computer.wait()"
    if env.opened_video == meta["item"]:
        return "computer.terminate(status='success')"
    if env.dropped_once and env.since_input_ms == 0:
        return "computer.wait()"
    return _click_wid("target_btn")


def step_env_deskforge(
    env,
    raw_py: str,
    *,
    history_lines: List[str],
    token_count: Optional[int] = None,
    extra_overclick_penalty: float = 0.25,
):
    """Execute one native DeskForge PyAutoGUI output on `CuaEpisodeEnv` and update receipt history."""
    was_satisfied = env._is_goal_satisfied()
    try:
        action = parse_deskforge_action(raw_py, env.cursor_norm)
    except (SyntaxError, TypeError, ValueError):
        obs, rb, done = env.step("MALFORMED_DESKFORGE_ACTION", token_count=token_count)
        history_lines.append(f"{raw_py.strip()[:60]} # failed")
        return obs, rb, done

    sanitized = sanitize_deskforge_output(raw_py)
    ril = format_ril([action])
    obs, rb, done = env.step(ril, token_count=token_count)
    # Sharpen stopping reward in GRPO: total -0.50 (-0.25 from env + -0.25 extra) for any action after completion.
    if was_satisfied and action.op != "done" and extra_overclick_penalty > 0.0:
        rb.r_eff -= float(extra_overclick_penalty)

    last_status = env.history[-1].status if env.history else "ok"
    if last_status in ("unchanged", "no_change"):
        history_lines.append(sanitized + " # no effect")
    elif last_status == "blocked":
        history_lines.append(sanitized + " # blocked")
    elif last_status == "failed":
        history_lines.append(sanitized + " # failed")
    else:
        history_lines.append(sanitized)
    return obs, rb, done
