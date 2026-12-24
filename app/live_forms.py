"""Resolve visible source facts and blank UIA destinations independently."""
from dataclasses import dataclass, field
import re

from app import interface
from app.windows_mouse import foreground
from app.windows_observer import WindowObserver

# Explicit equivalents only. Never infer a personal fact from a partial match.
ALIASES = {"e-mail":"email", "email address":"email", "phone number":"phone",
           "telephone":"phone", "zip code":"postal code", "postcode":"postal code",
           "given name":"first name", "surname":"last name"}
FIELDS = {"name","full name","first name","last name","email","phone","company",
          "city","country","postal code","address","street address","state","project",
          "order number","booking code","library id","class","unit","container","seat"}
GROUPS = {"group", "pane", "document", "grid", "item"}
REQUEST = re.compile(r"fill (?:in )?(?:the |this )?([\w -]+?)(?: in (?:the )?([\w -]+?))?"
                     r" from (?:the )?([\w -]+)", re.I)


def label(name):
    key = " ".join(name.casefold().rstrip(" :*").split())
    return ALIASES.get(key, key)


@dataclass(frozen=True)
class Binding:
    tag: str
    request: str
    key: str
    source: tuple
    target: tuple
    value: str = field(repr=False)


def resolve(request, tag, scan):
    match = REQUEST.fullmatch(request)
    if not match or interface.RISK.search(request):
        raise ValueError("Say Fill email in Shipping from Profile, using visible section names.")
    wanted, section, source = match.groups()
    wanted = label(wanted)
    nodes = [n for n,_ in scan.values()]

    def group(name):
        found = [n.uid for n in nodes if n.role in GROUPS and n.name.casefold()==name.casefold()]
        if len(found)!=1:
            raise ValueError("Name one unique visible source and destination section.")
        return found[0]

    def inside(node, uid):
        parent = node.parent
        for _ in range(23):
            if parent == uid:
                return True
            if parent not in scan:
                return False
            parent = scan[parent][0].parent
        raise ValueError("Cannot verify field ancestry.")

    src = group(source)
    dest = group(section) if section else None
    if src == dest:
        raise ValueError("Use distinct source and destination sections.")
    targets, facts = {}, {}
    for node, control in scan.values():
        if node.role == "field" and not inside(node,src) and (not dest or inside(node,dest)):
            key = label(control.Name)
            if wanted=="form" or wanted==key:
                if key not in FIELDS or key in targets:
                    raise ValueError("Ambiguous or unsupported field. Name just one field and its section.")
                targets[key] = node.uid
        if node.role=="text" and inside(node,src):
            name, sep, value = node.name.partition(":")
            if sep and label(name) in FIELDS:
                facts.setdefault(label(name), []).append((node.uid, value.strip()))
    if not dest and len({scan[uid][0].parent for uid in targets.values()})>1:
        raise ValueError("Name the destination section to avoid mixing records.")
    if not targets or len(targets)>6:
        raise ValueError("Name one visible field or a smaller form section.")
    bindings = []
    for key, uid in targets.items():
        if len(facts.get(key,()))!=1:
            raise ValueError(f"Need one visible {key} value in the named source.")
        origin, value = facts[key][0]
        if not value or len(value)>120 or not value.isprintable() or len(scan[origin][0].name)>=200:
            raise ValueError("Source value missing, truncated or too long.")
        bindings.append(Binding(tag,request,key,(src,origin),(dest,uid),value))
    return tuple(bindings)


def pattern(scan, binding):
    c = scan[binding.target[1]][1]
    if (c.IsPassword or c.IsOffscreen or not c.IsEnabled or label(c.Name)!=binding.key
            or tuple(c.GetRuntimeId())!=binding.target[1]):
        raise ValueError("Form control changed.")
    p = c.GetValuePattern()
    if not p or p.IsReadOnly:
        raise ValueError("Field is not editable.")
    return p


def plan(request, tag, hwnd, stop):
    scan = interface.inspect(hwnd, stop)
    bindings = resolve(request, tag, scan)
    if any(pattern(scan,b).Value!="" for b in bindings):
        raise ValueError("I only fill empty fields. Name a blank field.")
    return bindings


def apply(binding, hwnd, stop, verify):
    def guard():
        if (stop.is_set() or foreground()!=hwnd or
                WindowObserver().snapshot(hwnd).target_tag!=binding.tag):
            raise RuntimeError("Original form changed or stopped.")

    def fresh():
        guard()
        scan = interface.inspect(hwnd, stop)
        if binding not in resolve(binding.request,binding.tag,scan):
            raise RuntimeError("Source or destination changed.")
        return pattern(scan,binding)

    p = fresh()
    if p.Value!="":
        raise RuntimeError("Field is no longer empty.")
    guard()
    if not p.SetValue(binding.value, waitTime=0):
        raise RuntimeError("Field update unconfirmed. Inspect the form.")
    def matches():
        value = fresh().Value
        guard()
        return value==binding.value
    verify(matches, stop, "Field readback failed. Check the form before retrying.")
