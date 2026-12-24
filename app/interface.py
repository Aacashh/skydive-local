"""Shared browser and native accessibility view. No COM objects cross worker threads."""
from dataclasses import dataclass, replace
from collections import deque
import re
import time
import uiautomation as u
from app.windows_mouse import Mouse, foreground
from app.windows_observer import WindowObserver, observe
from app import selection_restore

ROLES = {"ListItemControl":"item","TreeItemControl":"item","DataItemControl":"item",
         "TabItemControl":"tab","HyperlinkControl":"link","MenuItemControl":"menu",
         "ButtonControl":"button","DocumentControl":"document","ListControl":"list",
         "PaneControl":"pane","GroupControl":"group","EditControl":"field",
         "DataGridControl":"grid","TableControl":"grid","TextControl":"text"}
NAV = {"item","link","tab","menu"}
RISK = re.compile(r"\b(?:send|submit|post now|pay|buy|delete|remove|transfer|sign out|purchase|install|download)\b",re.I)


@dataclass(frozen=True)
class Control:
    uid: tuple
    role: str
    name: str
    box: tuple
    focused: bool = False
    selected: bool = False
    scroll: float | None = None
    parent: tuple = ()
    ambiguous: bool = False

    def contains(self, point):
        x,y,r,b = self.box
        return bool(point and x<=point[0]<r and y<=point[1]<b)


@dataclass(frozen=True)
class Reference:
    tag: str
    node: Control
    direction: str = ""
    small: bool = False
    pointer: tuple | None = None
    request: tuple = ()
    evidence: tuple = ()


def onset_path(hwnd,point):
    """Capture accessible identities before a feed can reorder under a stationary pointer."""
    from concurrent.futures import Future
    from threading import Thread
    ready = Future()
    def worker():
        path = []
        try:
            with u.UIAutomationInitializerInThread():
                if foreground()!=hwnd:
                    return
                hit = u.ControlFromPoint(*point)
                for _ in range(12):
                    if not hit or hit.IsPassword or hit.NativeWindowHandle==hwnd:
                        break
                    if ROLES.get(hit.ControlTypeName) in NAV:
                        path.append((tuple(hit.GetRuntimeId()),hit.Name.strip()[:200]))
                    hit = hit.GetParentControl()
                if foreground()!=hwnd:
                    path.clear()
        except Exception:
            path.clear()
        finally:
            ready.set_result(tuple(path))
    Thread(target=worker,daemon=True).start()
    return ready


def inspect(hwnd,stop,*,navigation=False):
    root = u.ControlFromHandle(hwnd)
    queue = deque([(root,(),0)])
    found = {}
    duplicates = set()
    deadline = time.monotonic()+3
    for _ in range(600):
        if not queue:
            break
        if stop.is_set() or time.monotonic()>deadline or foreground()!=hwnd:
            raise RuntimeError("View changed or scan timed out.")
        c,parent,depth = queue.popleft()
        if depth and (c.IsOffscreen or c.IsPassword):
            continue
        role = ROLES.get(c.ControlTypeName)
        if role and c.IsEnabled:
            uid = tuple(c.GetRuntimeId())
            rect = c.BoundingRectangle
            box = (rect.left,rect.top,rect.right,rect.bottom)
            if uid and box[2]>box[0] and box[3]>box[1]:
                if uid in found and not navigation:
                    raise RuntimeError("Duplicate accessibility ID. Cannot verify this view.")
                if uid in found:
                    duplicates.add(uid)
                selected = False
                scroll = None
                if role in ("item","tab"):
                    p = c.GetPattern(u.PatternId.SelectionItemPattern)
                    selected = bool(p and p.IsSelected)
                if role in ("document","list","pane","grid","group"):
                    p = c.GetPattern(u.PatternId.ScrollPattern)
                    if p and p.VerticallyScrollable:
                        scroll = p.VerticalScrollPercent
                name = "" if role=="field" else c.Name.strip()[:200]
                # Keep both occurrences in the candidate pool. Neither may be bound.
                key = uid if uid not in found else (None,len(found))
                found[key] = (Control(uid,role,name,box,c.HasKeyboardFocus,selected,scroll,parent),c)
                parent = uid
        if role!="field":
            children = c.GetChildren()
            if depth>=(64 if navigation else 22) and children:
                raise RuntimeError("View too deep to establish a unique match.")
            queue.extend((child,parent,depth+1) for child in children)
    if queue:
        raise RuntimeError("Too many controls to establish a unique match.")
    # BFS visits parents before descendants. Quarantine only affected branches.
    if duplicates:
        for key,(node,c) in found.items():
            if node.uid in duplicates or node.parent in duplicates:
                duplicates.add(node.uid)
                found[key] = replace(node,ambiguous=True),c
    return found


def pointed_scroll(hwnd, point, stop):
    """Look up the nearest scrolling ancestor, proving it belongs to this window."""
    if not point or foreground()!=hwnd or stop.is_set():
        return None
    c = u.ControlFromPoint(*point)
    candidate = None
    deadline = time.monotonic()+1
    for _ in range(64):
        if not c or stop.is_set() or time.monotonic()>deadline or c.IsPassword:
            return None
        role = ROLES.get(c.ControlTypeName)
        if not candidate and role in ("document","list","pane","grid","group") and c.IsEnabled and not c.IsOffscreen:
            p = c.GetPattern(u.PatternId.ScrollPattern)
            if p and p.VerticallyScrollable and p.VerticalScrollPercent>=0:
                r = c.BoundingRectangle
                node = Control(tuple(c.GetRuntimeId()),role,c.Name.strip()[:200],
                               (r.left,r.top,r.right,r.bottom),scroll=p.VerticalScrollPercent)
                if node.uid and node.contains(point):
                    candidate = node,c
        if c.NativeWindowHandle==hwnd:
            return candidate if foreground()==hwnd else None
        c = c.GetParentControl()
    return None


def scoped_target(nodes, kind, wanted):
    """Resolve an explicit owner or card. Return its evidence for dispatch-time comparison."""
    matches = []
    if kind in ("chat","named_chat"):
        by_id = {n.uid:n for n in nodes}
        lists = {n.uid:n for n in nodes if n.role in ("list","grid","group","pane")
                 and spoken_label(n.name) in ("chats","all chats","messages","conversations","chat list")}
        for n in nodes:
            if n.role!="item":
                continue
            parent = n.parent
            while (parent in by_id and parent not in lists and not by_id[parent].ambiguous
                   and by_id[parent].role in ("pane","group")):
                parent = by_id[parent].parent
            if lists and parent not in lists:
                continue
            if not lists and kind=="chat" and parent:
                continue
            evidence = (lists[parent],) if parent in lists else ()
            label = n.name
            # Some chat rows expose their title and preview as separate text children.
            # Only the first label of an otherwise unnamed row in a chat list qualifies.
            if not label and evidence:
                title = next((c for c in nodes if c.parent==n.uid and c.role=="text" and c.name),None)
                if title and not title.ambiguous:
                    label = title.name
                    evidence += (title,)
            if kind=="named_chat" and spoken_label(re.split(r"[\n\r,]",label)[0])!=spoken_label(wanted):
                continue
            if not label or RISK.search(label) or n.ambiguous:
                raise ValueError("Name a unique visible chat.")
            matches.append((n,evidence))
        matches.sort(key=lambda pair:pair[0].box[1::-1])
        if len(matches)==1 or (kind=="chat" and wanted=="first" and len(matches)>1
                and matches[0][0].box[:2]!=matches[1][0].box[:2]):
            return matches[0]
        if kind=="named_chat":
            raise ValueError("Several matches. Name a unique chat." if matches else "No matching visible chat.")
        raise ValueError("Name one visible conversation, or say Open the first chat.")
    if kind=="story":
        for n in nodes:
            if n.role not in {"button","link","item"} or RISK.search(n.name):
                continue
            label = spoken_label(n.name).replace("’","'")
            owner = re.fullmatch(r"(?:view |open |watch )?([\w.@ -]+)'s story(?:, (?:unseen|seen|unviewed|viewed))?",label)
            if not owner:
                owner = re.fullmatch(r"(?:view )?story (?:by|from) ([\w.@ -]+)",label)
            if owner and owner[1] not in ("you","your","my","me") and (not wanted or owner[1]==wanted):
                matches.append((n,()))
        if matches and not wanted:  # Explicit "anyone": first in reading order.
            matches.sort(key=lambda pair:pair[0].box[1::-1])
            if len(matches)==1 or matches[0][0].box[:2]!=matches[1][0].box[:2]:
                return matches[0]
    elif kind=="device":
        for group in nodes:
            if group.role not in {"group","item","pane"}:
                continue
            children = [n for n in nodes if n.parent==group.uid]
            buttons = [n for n in children if n.role=="button" and spoken_label(n.name)=="connect"]
            labels = [group]+[n for n in children if n.role=="text"]
            hits = [n for n in labels if not RISK.search(n.name)
                    and re.search(r"(?<!\w)"+re.escape(wanted)+r"(?!\w)",spoken_label(n.name))]
            if hits and buttons:
                if (len(hits)!=1 or len(buttons)!=1 or group.ambiguous or hits[0].ambiguous
                        or buttons[0].ambiguous or len(hits[0].name)>=200):
                    raise ValueError("Name a unique device card.")
                matches.append((buttons[0],(group,hits[0])))
    if len(matches)!=1:
        if kind=="story":
            raise ValueError("Name one visible story owner. I need a labeled story link or button.")
        raise ValueError("Name one visible device with its own Connect button.")
    return matches[0]


def spoken_label(text):
    text = text.casefold().replace("&", " and ")
    return " ".join(re.sub(r"\bwi[- ‑]?fi\b", "wifi", text).split())


def choose(nodes, query, roles, pointer=None, recent=None):
    pool = [n for n in nodes if n.role in roles and n.name and not RISK.search(n.name)]
    if query:
        wanted = spoken_label(query)
        pool = [n for n in pool if spoken_label(n.name)==wanted or
                (n.role=="item" and spoken_label(re.split(r"[\n\r,]",n.name)[0])==wanted)]
    else:
        pointed = [n for n in pool if n.contains(pointer)]
        focused = [n for n in pool if n.focused]
        selected = [n for n in pool if n.selected]
        pool = pointed or focused or selected or [n for n in pool if recent and
                    (n.uid,n.name)==(recent.uid,recent.name)]
    if len(pool)!=1:
        raise ValueError("Several matches. Use a unique label." if pool else
                         "No unique accessible target. Point at the item or name its visible label.")
    return pool[0]


def scroll_region(nodes,pointer,query=""):
    regions = [n for n in nodes if n.scroll is not None and 0<=n.scroll<=100]
    if query:
        labels = [n for n in nodes if query.casefold() in n.name.casefold().split()]
        if not labels:
            raise ValueError("Cannot verify the requested section.")
        regions = [n for n in regions if n in labels or any(c.parent==n.uid or n.parent==c.uid for c in labels)]
    pointed = [n for n in regions if n.contains(pointer)]
    if pointed:
        regions = sorted(pointed,key=lambda n:(n.box[2]-n.box[0])*(n.box[3]-n.box[1]))
        if len(regions)>1 and regions[0].box!=regions[1].box:
            return regions[0]
    if len(regions)!=1:
        raise ValueError("Point inside one accessible scrolling region.")
    return regions[0]


def apply(ref, hwnd, stop):
    def guard():
        if stop.is_set() or WindowObserver().snapshot(hwnd).target_tag != ref.tag or foreground()!=hwnd:
            raise RuntimeError("The original view changed.")
    guard()
    if ref.pointer:
        pair = pointed_scroll(hwnd,ref.pointer,stop)
    else:
        scan = inspect(hwnd,stop,navigation=True)
        pair = scan.get(ref.node.uid)
        if ref.request:
            try:
                current = scoped_target([n for n,_ in scan.values()],*ref.request)
            except ValueError:
                current = None
            if current!=(ref.node,ref.evidence):
                raise RuntimeError("The requested control or its group changed.")
    if not pair or pair[0]!=ref.node or pair[0].ambiguous:
        raise RuntimeError("The control changed. Please repeat.")
    node,c = pair
    mouse = Mouse(hwnd,stop,time.monotonic()+4)
    if ref.direction:
        up = ref.direction=="up"
        if node.scroll==(0 if up else 100):
            raise RuntimeError("Already at the edge.")
        guard()
        pattern = c.GetPattern(u.PatternId.ScrollPattern)
        amount = u.ScrollAmount
        delta = (amount.SmallDecrement if up else amount.SmallIncrement) if ref.small else (
            amount.LargeDecrement if up else amount.LargeIncrement)
        mouse.check(ref.pointer)
        pattern.Scroll(amount.NoAmount,delta,waitTime=0)
        def moved():
            guard()
            now = pattern.VerticalScrollPercent
            return now>=0 and (now<node.scroll if up else now>node.scroll)
        observe(moved,stop,"No verified scroll movement.")
        return None
    if node.selected:
        raise RuntimeError("Already selected.")
    prior = selection_restore.before_click(c)
    rect = c.BoundingRectangle
    point = rect.xcenter(),rect.ycenter()
    mouse.glide(point)
    guard()
    hit = u.ControlFromPoint(*point)
    for _ in range(8):
        if not hit or tuple(hit.GetRuntimeId())==node.uid:
            break
        if hit.ControlTypeName in ("ButtonControl","HyperlinkControl","EditControl","CheckBoxControl"):
            raise RuntimeError("An embedded action covers the item.")
        hit = hit.GetParentControl()
    if (not hit or tuple(hit.GetRuntimeId())!=node.uid or c.Name.strip()[:200]!=node.name
            or not c.IsEnabled or c.IsOffscreen):
        raise RuntimeError("The control moved.")
    mouse.press()
    if prior:
        return selection_restore.after_click(c,prior,WindowObserver().snapshot(hwnd).target_tag)
