"""Bound YouTube search and playback using the browser's accessibility tree."""
from collections import deque
from dataclasses import dataclass
import re
import time
from urllib.parse import parse_qs, urlsplit

import uiautomation as u
from app.windows_mouse import Mouse, Input, KeyboardInput, Payload, emit, foreground, identity
from app.windows_observer import observe


@dataclass(frozen=True)
class Search:
    query: str
    play: bool
    explicit_site: bool


def parse(text):
    site = r"(?:www\.)?you ?tube(?:\.com)?"
    prefix = re.match(rf"(?:(?:go to|open|visit) {site},? (?:and then |and |then )?|on {site}[, ]+)", text, re.I)
    if prefix:
        text = text[prefix.end():]
    suffix = re.search(rf" (?:on|in) {site}$", text, re.I)
    if suffix:
        text = text[:suffix.start()]
    search = re.fullmatch(rf"search (?:({site}) )?(?:for )?(.+)", text, re.I)
    video = re.fullmatch(r"(?:open|play|watch|find) (?:me )?(?:a |the )?(.+?)(?:['’]s)? videos?", text, re.I)
    if not search and not video:
        return None
    explicit = bool(prefix or suffix or (search and search[1]))
    query = (search[2] if search else video[1]).strip()
    play = not search and not text.lower().startswith("find ")
    if (not re.fullmatch(r"[\w][\w &.'’+,-]{0,149}", query)
            or re.search(r"\b(?:then|instead|cancel|never|stop|don't|don’t|not)\b|"
                         r"(?:\band\b|,)\s*(?:open|play|send|delete|type|press|click|close|search)\b", query, re.I)
            or query.casefold() in ("a","the","this","that","for","youtube","youtube for")):
        raise ValueError("Say one video title or search phrase.")
    return Search(query, play, explicit)


def _url(control):
    value = control.GetValuePattern() or control.GetLegacyIAccessiblePattern()
    if value:
        parsed = urlsplit(value.Value or "")
        if parsed.scheme=="https" and parsed.netloc.lower() in ("www.youtube.com","youtube.com"):
            return parsed


def _walk(root, check):
    """Never descend into frames or editors. Stop on partial scans."""
    queue = deque(root.GetChildren())
    deadline = time.monotonic()+3
    for _ in range(600):
        if not queue:
            return
        check()
        if time.monotonic()>deadline:
            raise RuntimeError("YouTube view timed out.")
        node = queue.popleft()
        if node.IsOffscreen or node.IsPassword:
            continue
        if node.IsEnabled:
            yield node
        if node.ControlTypeName not in ("DocumentControl","EditControl","ComboBoxControl","HyperlinkControl"):
            queue.extend(node.GetChildren())
    if queue:
        raise RuntimeError("Too many controls to verify YouTube.")


def document(hwnd, check):
    pages = [n for n in _walk(u.ControlFromHandle(hwnd),check)
             if n.ControlTypeName=="DocumentControl"]
    if len(pages)==1 and (url:=_url(pages[0])):
        return pages[0], url


def _search_box(node):
    return (node.ControlTypeName in ("EditControl","ComboBoxControl")
            and node.Name.strip().casefold() in ("search","search youtube","youtube search"))


def _field(doc, check):
    fields = [n for n in _walk(doc,check) if _search_box(n)]
    if not fields:
        return None
    if len(fields)!=1 or not fields[0].GetRuntimeId():
        raise RuntimeError("Need one visible YouTube search box.")
    return fields[0]


def _result_link_id(node, words):
    if node.ControlTypeName!="HyperlinkControl" or not words.issubset(re.findall(r"\w+",node.Name.casefold())):
        return None
    url = _url(node)
    if url and url.path=="/watch":
        ids = parse_qs(url.query).get("v",[])
        if len(ids)==1 and re.fullmatch(r"[\w-]{11}",ids[0],re.ASCII):
            return ids[0]


def _result(doc, words, check):
    for node in _walk(doc,check):
        if video_id:=_result_link_id(node,words):
            return node, video_id


def execute(hwnd, bound, request, stop, visit):
    def check():
        if stop.is_set() or foreground()!=hwnd or identity(hwnd)[0]!=bound[0]:
            raise RuntimeError("Browser focus changed.")

    def page():
        check()
        return document(hwnd,check)

    def after_navigation(previous):
        check()
        fresh = Mouse(hwnd,stop,time.monotonic()+12)
        if previous.last!=fresh.last:
            raise RuntimeError("You have control. YouTube action stopped.")
        return fresh

    mouse = Mouse(hwnd,stop,time.monotonic()+12)
    current = page()
    mouse.check()
    if not current:
        if not request.explicit_site:
            raise RuntimeError("Focus YouTube or say Search YouTube for a title.")
        visit(hwnd,bound,"https://youtube.com",stop)
        current = observe(page,stop,"YouTube page not confirmed.",6)
        mouse = after_navigation(mouse)
    doc, original = current
    field = observe(lambda:_field(doc,mouse.check),stop,"No visible YouTube search box.",4)
    uid = tuple(field.GetRuntimeId())
    value = field.GetValuePattern()
    if not value or value.IsReadOnly:
        raise RuntimeError("Cannot verify the YouTube search box.")
    before = value.Value
    mouse.check()
    field.SetFocus()

    def focused(expected):
        mouse.check()
        active = u.GetFocusedControl()
        if (not active or not field.HasKeyboardFocus or tuple(active.GetRuntimeId())!=uid
                or field.IsOffscreen or field.IsPassword or not field.IsEnabled or not _search_box(field)
                or _url(doc)!=original or value.Value!=expected):
            raise RuntimeError("YouTube search focus or text changed.")
        mouse.check()

    focused(before)
    value.SetValue(request.query)
    focused(request.query)
    emit(*(Input(1,Payload(key=KeyboardInput(key=13,flags=f))) for f in (0,2)))

    def results():
        current = page()
        if current:
            doc,url = current
            if url.path=="/results" and parse_qs(url.query).get("search_query")==[request.query]:
                return doc

    observe(results,stop,"YouTube search results not confirmed.",6)
    if not request.play:
        return
    # Search may have replaced the document and changed the window title.
    words = set(re.findall(r"\w+",request.query.casefold()))

    def matching_link():
        doc = results()
        if not doc:
            raise RuntimeError("YouTube results changed.")
        return _result(doc,words,check)

    link, video_id = observe(matching_link,stop,"No matching visible YouTube video.",5)
    mouse = after_navigation(mouse)
    invoke = link.GetPattern(u.PatternId.InvokePattern)
    if not invoke or link.IsOffscreen or not link.IsEnabled or not results() or _result_link_id(link,words)!=video_id:
        raise RuntimeError("Video link changed or cannot be opened.")
    mouse.check()
    invoke.Invoke()

    def opened():
        current = page()
        if current:
            url = current[1]
            return url.path=="/watch" and parse_qs(url.query).get("v")==[video_id]
    observe(opened,stop,"Video page not confirmed.",6)
