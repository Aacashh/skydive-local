"""Run the same four layouts twice, with no speech. Compare against the two saved runs."""
import json,os,statistics,subprocess,sys,time
from pathlib import Path
import psutil
from training.local_adapter import build


def summarize(reports):
    edits=[e for r in reports for t in r["trials"] for e in t["decisions"]]
    verified=[e for e in edits if "verified_ms" in e]
    return dict(attempts=len(edits),first_correct=sum("retry_choice" not in e for e in verified),
                verified=len(verified),drafts=sum(t["verified"] for r in reports for t in r["trials"]),
                submissions=sum(r["submissions"] for r in reports),
                median_edit_ms=round(statistics.median(e["verified_ms"] for e in verified),2) if verified else None,
                peak_vram_mib=max(r["peak_gpu_used_mib"] for r in reports))


def compare(folder):
    models=Path("training/output/local-models").resolve()
    build(models,folder)
    base=[json.loads(Path("docs/results",name+".json").read_text()) for name in ("draft","draft-repeat")]
    reports=[]
    for i in range(2):
        for _ in range(180):
            if psutil.virtual_memory().available>=1150*2**20: break
            time.sleep(5)
        task=subprocess.run([sys.executable,"-X","utf8","-B","-m","tools.form_demo","draft","--cases","4"],
                            env=dict(os.environ,OLLAMA_MODELS=str(models)),stdout=subprocess.PIPE,
                            text=True,encoding="utf8",timeout=600)
        print(task.stdout,flush=True)
        report=json.loads(task.stdout.splitlines()[-1])
        if report.get("stop_reason") or report.get("error"):
            raise RuntimeError("Test stopped. No further edits.")
        if report["model_digest"]==base[0]["model_digest"]: raise RuntimeError("Base manifest in use")
        logfile=Path(task.stdout.splitlines()[0].split(". Stop with")[0].removeprefix("Output "))/"ollama.log"
        if "--lora" not in logfile.read_text(errors="replace"): raise RuntimeError("Missing adapter flag")
        reports.append(report)
        (folder/f"draft-{i}.json").write_text(json.dumps(report,indent=2))
    comparison=dict(baseline=summarize(base),tuned=summarize(reports))
    print(comparison,flush=True)
    (folder/"comparison.json").write_text(json.dumps(comparison,indent=2))


if __name__=="__main__":
    compare(Path(sys.argv[1]))
