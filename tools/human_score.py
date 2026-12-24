"""Compare live-style clips to editable references. No model calls or desktop input."""
import csv
import json
from pathlib import Path
import re
from statistics import median

from tools.navigation_eval import predict

OUT = Path("runs/human-eval")


def words(text):
    text = re.sub(r"(?<=\w)\.(?=[a-z])", " dot ", text.casefold())
    text = re.sub(r"\balright\b", "all right", text)
    text = re.sub(r"\bok\b","okay",text)
    return re.findall(r"\w+",text.replace("'","").replace("’",""))


def distance(a,b):
    prev = list(range(len(b)+1))
    for i,x in enumerate(a,1):
        row = [i]
        for j,y in enumerate(b,1):
            row.append(min(prev[j]+1,row[-1]+1,prev[j-1]+(x!=y)))
        prev = row
    return prev[-1]


def score(models, references=Path("human_references.json"), folder=Path("huma_eval_audio"), out=OUT):
    refs = json.loads(references.read_text(encoding="utf-8-sig"))
    index = {(r["file"],r["start"]):r for r in refs}
    if len(index)!=len(refs):
        raise ValueError("Duplicate clip in references")
    summary = []
    details = []
    for model in models:
        rows = json.loads((out/(model+".json")).read_text(encoding="utf8"))
        if {(r["file"],r["start"]) for r in rows} != set(index) or len(rows)!=len(refs):
            raise ValueError(f"{model} clip boundaries differ. Review the reference file before scoring.")
        errors = total = exact = count = passed = tasks = 0
        for row in rows:
            ref = index[row["file"],row["start"]]
            expected = ref.get("expected","")
            actual = predict(row["text"],ref) if expected else ""
            if expected:
                tasks += 1
                passed += actual==expected
            edits = ""
            if ref["reference"] is not None:
                a,b = words(ref["reference"]),words(row["text"])
                edits = distance(a,b)
                total += len(a)
                errors += edits
                exact += edits==0
                count += 1
            details.append(dict(model=model,**row,reference=ref["reference"],edits=edits,
                                expected=expected,planned=actual))
        summary.append(dict(model=model,wer_pct=round(100*errors/total,1) if total else None,
                            exact=f"{exact}/{count}",targets=f"{passed}/{tasks}",
                            median_ms=round(median(r["ms"] for r in rows))))
    for name,items in [("comparison",details),("summary",summary)]:
        with (out/(name+".csv")).open("w",newline="",encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f,fieldnames=items[0])
            writer.writeheader()
            for item in items:
                writer.writerow({k:"'"+v if isinstance(v,str) and v.startswith(("=","+","-","@"))
                                 else v for k,v in item.items()})
    from tools.voice_report import report
    report(out,folder,summary,details)
    for row in summary:
        print(row)


if __name__=="__main__":
    import sys
    score(sys.argv[1:] or sorted(p.stem for p in OUT.glob("*.json")))
