"""Static offline review page with time-aligned playback of local source files."""
from html import escape
import os
from urllib.parse import quote


def report(out, folder, summary, details):
    groups = {}
    for row in details:
        groups.setdefault((row["file"],row["start"]),[]).append(row)
    with (out/"review.html").open("w",encoding="utf8") as f:
        def emit(value):
            print(value,file=f)
        emit("""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Local voice comparison</title>
<style>
body{font:16px/1.5 system-ui;margin:36px auto;max-width:1060px;padding:0 20px;color:#193b39;background:#f4f7f6}
table{width:100%;background:white;border-collapse:collapse;margin:14px 0}
td,th{padding:8px 14px;text-align:left;overflow-wrap:anywhere;border-bottom:1px solid #dae3e2}
th{background:#143c39;color:white}tr.bad{background:#fff1df}
small{color:#486864}h1,h2{line-height:1.25}
section{margin-top:32px}h2{font-size:20px;margin:6px 0}
button,select{background:white;border:1px solid #adbfbc;border-radius:6px;padding:8px;font:inherit;color:inherit}
button{cursor:pointer}header{position:sticky;top:0;background:#f4f7f6;display:flex;flex-wrap:wrap;align-items:center;gap:16px;padding:12px 0;border-bottom:1px solid #adbfbc}
</style>
<h1>Local voice comparison</h1>
<p>Lower word error is better. Exact counts use normalized text. Targets count the correct action and destination in a simulated view. Replay time excludes model loading and waiting for you to finish speaking.</p>
<table><tr><th>Model</th><th>Word error</th><th>Exact clips</th><th>Targets</th><th>Median replay</th></tr>""")
        for row in sorted(summary,key=lambda r:r["wer_pct"] if r["wer_pct"] is not None else float("inf")):
            emit(f'<tr><td>{escape(row["model"])}</td><td>{row["wer_pct"]}%</td>'
                 f'<td>{row["exact"]}</td><td>{row["targets"]}</td><td>{row["median_ms"]} ms</td></tr>')
        emit("""</table><p>Pause Live with F8 before playback. Highlighted rows contain word or target errors.</p>
<header><select aria-label="Filter clips"><option>All clips</option><option>Scored targets</option>
<option>Unscored clips</option></select><audio controls></audio><span id="now"></span></header>""")
        for (name,t),rows in groups.items():
            first = rows[0]
            source = folder/name
            try:
                url = quote(os.path.relpath(source,out).replace("\\","/"))
            except ValueError:
                url = source.resolve().as_uri()
            kind = 1 if first["expected"] else 2 if first["reference"] is None else 0
            emit(f'<section data-kind="{kind}"><button data-url="{escape(url)}" data-start="{t}" '
                 f'data-end="{t+first["seconds"]}">Play clip</button> '
                 f'<small>{escape(name)} · {t:.2f} s</small>')
            emit(f'<h2>{escape(first["reference"] or "Unscored")}</h2>')
            if first["expected"]:
                emit("Expected target · "+escape(first["expected"]))
            emit("<table><tr><th>Model</th><th>Transcript</th><th>Word edits</th><th>Planned target</th></tr>")
            for row in rows:
                bad = bool(row["edits"]) or row["planned"]!=row["expected"]
                emit(f'<tr class="{"bad" if bad else ""}"><td>{escape(row["model"])}</td>'
                     f'<td>{escape(row["text"] or "No transcript")}</td><td>{row["edits"]}</td>'
                     f'<td>{escape(row["planned"])}</td></tr>')
            emit("</table></section>")
        emit("""<script>
const player=document.querySelector("audio")
document.querySelector("select").onchange=e=>{
 const i=e.target.selectedIndex
 for(const s of document.querySelectorAll("section"))s.hidden=i!==0 && +s.dataset.kind!==i
}
for(const b of document.querySelectorAll("button"))b.onclick=()=>{
 const {url,start,end}=b.dataset
 document.querySelector("#now").textContent=b.nextElementSibling.textContent
 player.src=url+"#t="+start+","+end
 player.play().catch(()=>document.querySelector("#now").textContent="Unable to play the source file")
}
</script></html>""")
