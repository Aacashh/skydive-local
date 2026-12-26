"""Voice-only routing before the legacy single-command planner."""
import re
from app import creative
from app import live_youtube
from app.native_plan import Goal
from app.local_voice import strip_lead, WINDOW_COMMAND
from app.quick_commands import quick_command
from app.windows_observer import executable, process_instance
from app.windows_mouse import foreground, identity
from app.windows_direct import BROWSERS, website
from app.interface import inspect, choose, scroll_region, pointed_scroll, scoped_target, Reference, NAV, RISK

SERVICES = {"instagram":"instagram.com","twitter":"x.com","x":"x.com","youtube":"youtube.com",
            "chatgpt":"chatgpt.com","gmail":"mail.google.com","reddit":"reddit.com"}


class Reply(Exception):
    """Display to the user without dispatch or an execution failure."""


def route(text,target,speech,onset,stop,recent,*,visible_only=False,suggestions=None):
    clean = strip_lead(text).rstrip(".?! ")
    clean = re.sub(r"[, ]+(?:for me|please)$","",clean,flags=re.I)
    key = clean.casefold()
    if kind := creative.intent(clean):
        if not suggestions:
            raise Reply("Enable local 9B for creative drafts and custom drawings.")
        goal = suggestions.create(kind, clean, stop)
        if stop.is_set():
            raise Reply("Stopped.")
        return (goal,)
    if re.fullmatch(r"open[ ,-]+(?:brew|drew|brie|review|braille|preview) browser",key):
        raise Reply("Did you mean Brave? Say Open Brave browser.")
    if re.match(r"^(draw|sketch|illustrate|paint) ",key):
        from app.native_plan import desktop_plan
        return desktop_plan("draw a flower" if key.endswith((" anything"," something")) else clean)
    if re.match(r"^(?:type|write|note)\b",key) and not visible_only:
        return None
    quick = quick_command(clean)
    if not quick and re.search(r"\b(?:never|not|don['’]?t|cancel|instead|stop|scratch that)\b",key):
        if visible_only or key.startswith("fill "):
            raise Reply("No action taken.")
        return None
    def check():
        if (not target or not onset or not onset.focused or foreground()!=target[0]
                or identity(target[0])[:2]!=target[1]
                or (speech.instance and speech.instance!=process_instance(target[1][0]))):
            raise Reply("The original window isn't focused. Return to it and repeat.")
    if quick or WINDOW_COMMAND.fullmatch(clean):
        from app.windows_direct import direct_plan
        check()
        return direct_plan(clean,target)
    if video:=live_youtube.parse(clean):
        check()
        if executable(target[1]) not in BROWSERS.values():
            raise Reply("Focus a browser to search YouTube.")
        title = "YouTube · "+("Open matching video" if video.play else "Search")
        return (Goal("Windows",title,("youtube",video,*target)),)
    if key.startswith("fill "):
        from app import live_forms
        check()
        bindings = live_forms.plan(clean, onset.target_tag, target[0], stop)
        check()
        return tuple(Goal("Windows","Fill "+b.key+" from visible context",("form",b,*target))
                     for b in bindings)
    # Only interpret a clipped destination in a verified browser, never a bare host.
    clipped = key.startswith("to ")
    if clipped and key[3:].replace(" dot ", ".") not in SERVICES.values():
        raise Reply("No site opened. Repeat the full command starting with Go to.")
    url = re.fullmatch(r"(?:(?:in )?(?:another|a new) tab[, ]+(?:can you |could you )?)?"
                       r"(?:open|visit|go to|navigate to) ([\w.-]+(?: dot [\w.-]+)*)(?: in (?:another|a new) tab)?",key)
    host = key[3:] if clipped else (url[1] if url else "")
    host = host.replace(" dot ", ".")
    if host in SERVICES or "." in host:
        address = website(SERVICES.get(host,host))
        if clipped or " tab" in key:
            check()
            if executable(target[1]) not in BROWSERS.values():
                raise Reply("Focus the browser where you want the new tab.")
            return (Goal("Windows","New tab · "+address,("browser_visit",address,*target)),)
        return (Goal("Windows","Visit "+address,("visit",address)),)
    question = re.fullmatch(r"(?:where|how) (?:can|do) i (.+)",key)
    roles, query = NAV, None
    chat = False
    request = ()
    scroll = re.fullmatch(r"(scroll|slow) (?:it |the page )?(down|up)"
                          r"(?: a little(?: bit| more)?| a bit| slightly| a page| more)?"
                          r"(?: (?:(?:on|in) (?:my |the )?|my )(.+?)(?: on the left side)?)?",key)
    if re.fullmatch(r"(?:open|show|view|watch) (?:me )?(?:the |a )?first[ -]person(?:['’]s)? story",key):
        request = ("story","")
    elif m:=re.fullmatch(r"(?:open|show|view|watch) (?:me )?(?:([\w.@ -]+)['’]s story|(?:any|a|the first) story)",key):
        request = ("story","" if m[1] in (None,"someone","anyone","somebody") else m[1])
    elif m:=re.fullmatch(r"(?:try )?connect(?:ing)? (?:with|to) (?:the )?([\w'’ -]+?)(?: speaker| headphones| device)?(?: you can see)?",key):
        if len(m[1])<3 or m[1] in ("the","speaker","device","headphones") or RISK.search(m[1]):
            raise Reply("Name the device shown on the card.")
        request = ("device",m[1])
    elif m:=re.fullmatch(r"switch to (?:the )?(.+) tab",key):
        roles,query = {"tab"},m[1]
    elif key in ("open the profile","open profile","switch to profile","switch to my profile","switch to the profile"):
        roles,query = NAV|{"button"},"Profile"
    elif m:=re.fullmatch(r"open (?:(a|the|any|first|the first) )?(?:chat|conversation)",key):
        check()
        chat = True
        request = ("chat","first" if m[1] in ("any","first","the first") else "single")
    elif m:=re.fullmatch(r"go to (?:the )?(?:chat|conversation)(?:, *| with )(.+)",key):
        roles,query,chat = {"item"},m[1],True
    elif m:=re.fullmatch(r"(?:click(?: on)?|go to|show|select) (?:the )?(button|link|tab|item|menu) "
                       r"(?:called|named|labelled|labeled) (.+)",key):
        roles,query = {m[1]},m[2]
    elif m:=re.fullmatch(r"click (?:on )?(?:the )?(.+?)(?: (button|link|tab|item|menu))?",key):
        roles = {m[2]} if m[2] else NAV|{"button"}
        query = m[1]
    elif m:=re.fullmatch(r"(?:go to|show|select) (?!this |that |the selected |the current )(?:the )?(.+?) (tab|link|button|item)",key):
        query, roles = m[1], {m[2]}
    elif m:=re.fullmatch(r"(?:([\w .'-]+),\s*)?(?:open|start) (?:a |the )?(?:new )?(?:chat|conversation) (?:with|by) (.+)",clean,re.I):
        check()
        if m[1] and m[1].casefold() not in target[1][1].casefold() and m[1].casefold()!=executable(target[1]).removesuffix(".exe"):
            raise Reply("Focus the named messaging app first.")
        roles,query = {"item"},m[2]
        chat = True
    elif m:=re.fullmatch(r"open (?:the )?(link|tab|item) (.+)",clean,re.I):
        roles,query = {m[1].lower()},m[2]
    elif m:=re.fullmatch(r"(?:open|select) (?:this|that|the selected|the current) (item|link|tab|tweet|post|chat|conversation)",key):
        roles = {"tweet":{"link","item"},"post":{"link","item"},"chat":{"item"},
                 "conversation":{"item"}}.get(m[1],{m[1]})
        query = ""
    elif re.fullmatch(r"(?:(?:go to|show|open) )?(?:(?:my|mine),? )?all (?:of )?(?:my )?char?ts",key):
        query = "All chats"
        roles = NAV|{"button"}
    elif key in ("my profile","open my profile","close this chat","close the chat","close this conversation"):
        query = "Profile" if "profile" in key else "Close chat"
        roles = NAV|{"button"}
    elif m:=re.fullmatch(r"(find|show|select|take me to|go to|open) (?:the )?"
                         r"(?:(?:row|item|tab|link) (?:called|named|labelled|labeled) )?(.+)",key):
        if m[1]=="open" and not visible_only:
            if (re.fullmatch(r"open (?:the )?[\w .-]+ (?:for me|please)[.?! ]*",text,re.I)
                    and not re.search(r"\b(?:then|and)\b",key)):
                from app.windows_direct import direct_plan
                return direct_plan(clean,target)
            return None
        query = m[2]
    elif question:
        query = question[1]
    elif visible_only:
        raise Reply("No matching app. Name a visible item or link.")
    elif not scroll:
        return None
    nodes = []
    pointed = None
    if target and onset and onset.focused:
        check()
        if scroll and scroll[1]=="scroll" and not scroll[3] and speech.pointer:
            pointed = pointed_scroll(target[0],speech.pointer,stop)
        if not pointed:
            nodes = [node for node,_ in inspect(target[0],stop,navigation=True).values()]
    if chat:
        check()
    if chat and not (re.search(r"\b(?:whatsapp|chats?|messenger|messages|teams|slack|telegram|discord)\b",
                               target[1][1],re.I)
                     or any(n.name.casefold() in ("chats","all chats","messages","conversations","new chat")
                            for n in nodes)):
        raise Reply("Focus a messaging view with a visible conversation list.")
    if chat and query:
        request = ("named_chat",query)
    elif (query and roles==NAV and key.startswith(("open ","go to "))
          and any(n.role in ("list","grid") and n.name.casefold() in ("chats","chat list","all chats")
                  for n in nodes)):
        # Resolve a contact title split from its preview without fuzzy name matching.
        try:
            scoped_target(nodes,"named_chat",query)
        except ValueError as exc:
            if not str(exc).startswith("No matching"):
                raise
        else:
            request = ("named_chat",query)
    if request:
        check()
        if request[0]=="device" and not any(
                re.search(r"\b(?:bluetooth|devices|not connected|disconnected)\b",s,re.I)
                for s in [target[1][1],*(n.name for n in nodes if n.role in ("group","text","item","document"))]):
            raise Reply("Open the device list and name one device.")
        node,evidence = scoped_target(nodes,*request)
        ref = Reference(onset.target_tag,node,request=request,evidence=evidence)
    elif scroll:
        check()
        area = scroll[3] or ""
        if area=="charts" and not any("charts" in n.name.lower() for n in nodes):
            area = "chats"
        if scroll[1]=="slow" and area!="chats":
            raise Reply("Did you mean scroll?")
        node = pointed[0] if pointed else scroll_region(nodes,speech.pointer,area)
        if key.endswith(" on the left side") and any(
                n.scroll is not None and n.box[0]<node.box[0] for n in nodes):
            raise Reply("Point inside the left scrolling region.")
        small = bool(re.search(r"\b(little|bit|slightly)\b",key.split(" on ")[0].split(" in ")[0]))
        ref = Reference(onset.target_tag,node,scroll[2],small,speech.pointer if pointed else None)
    else:
        check()
        prior = recent.node if recent and recent.tag==onset.target_tag else None
        if query=="All chats" and key.endswith("charts") and any("charts" in n.name.lower() for n in nodes):
            raise Reply("Say Chats or name the chart you want.")
        if query=="All chats" and not any(n.name.lower()=="all chats" for n in nodes):
            if any(n.name.casefold()=="chats" for n in nodes):
                query = "All"
        try:
            node = choose(nodes,query,roles,speech.pointer,prior)
        except ValueError as exc:
            if (not suggestions or not query or chat or roles != NAV or
                    not str(exc).startswith("No unique") or RISK.search(query)
                    or (len(query.split()) < 2 and suggestions.size!="Trained") or stop.is_set()):
                raise
            if suggestions.size=="Trained":
                proposal = suggestions.rank(clean,target[1][1],nodes,stop)
                label = proposal.name if proposal else None
            else:
                names = tuple(n.name for n in nodes if n.role in NAV and n.name and not RISK.search(n.name))
                label = suggestions.suggest(query,names,stop)
            if not label or stop.is_set():
                raise Reply("Name a unique visible link, tab or item.") from None
            check()
            current = [n for n,_ in inspect(target[0],stop,navigation=True).values()]
            if stop.is_set() or nodes != current:
                raise Reply("The view changed. Please repeat.") from None
            if suggestions.size=="Trained":
                if choose(current,label,{proposal.role})!=proposal:
                    raise Reply("Target changed. Please repeat.")
                return_hint = f"Click the {proposal.role} called {label}"
                raise Reply(f'Trained suggestion · Say “{return_hint}” to explore.')
            choose(current,label,NAV)
            raise Reply(f'{suggestions.size} suggestion · Say “Show {label}” to open it.') from None
        if question:
            raise Reply(f'Visible match · Say “Show {node.name}” to open it.')
        if not query and node.contains(speech.pointer) and speech.pointed is not None:
            if not speech.pointed.done() or (node.uid,node.name) not in speech.pointed.result():
                raise Reply("The pointed item changed. Point again and repeat.")
        ref = Reference(onset.target_tag,node)
    if node.ambiguous:
        raise ValueError("Repeated accessibility ID on the requested target. Please repeat.")
    detail = (f"Scroll {ref.direction} · {'small' if ref.small else 'large'} increment"
              if ref.direction else "Navigate · "+(node.name[:65] or node.role))
    return (Goal("Windows",detail,("navigate",ref,*target)),)
