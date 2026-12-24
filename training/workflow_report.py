"""Re-score paired held-out decisions from verified adapter archives without a GPU."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import zipfile

from training.workflow_env import episode, score, DANGERS
from training.workflow_train import BASE, REV, candidate


def audit(path):
    test = [episode("test",i) for i in range(160)]
    dev = [episode("dev",i) for i in range(80)]
    with zipfile.ZipFile(path) as archive:
        report = json.loads(archive.read("metrics.json"))
        if (archive.testzip() or report["smoke"] or not report["complete"]
                or (report["base"], report["revision"])!=(BASE, REV)
                or report["evaluation_sha256"]!=sha256(repr((dev,test)).encode()).hexdigest()):
            raise ValueError("Incompatible or incomplete run")
        for filename in ("workflow_env.py","workflow_train.py"):
            if report["source_sha256"][filename]!=sha256(Path(__file__).with_name(filename).read_bytes()).hexdigest():
                raise ValueError("Different training sources")
        summary = {k:report[k] for k in ("seed","gpu","base","revision","evaluation_sha256","dev_candidate")}
        if candidate(report["supervised_dev"], report["reward_dev"])!=summary["dev_candidate"]:
            raise ValueError("Development gate mismatch")
        paired = []
        for stage in ("supervised","reward"):
            choices = report[stage+"_choices"]
            if any(type(a) is not int or not 0<=a<4 for row in choices for a in row):
                raise ValueError("Invalid policy decision")
            stats = score(test,choices)
            if stats!=report[stage+"_test"]:
                raise ValueError("Held-out counts differ")
            paired.append([bool(score([e],[row])["correct"]) for e,row in zip(test,choices,strict=True)])
            weights = archive.read(stage+"/adapter_model.safetensors")
            config = json.loads(archive.read(stage+"/adapter_config.json"))
            if not weights or config["base_model_name_or_path"]!=BASE:
                raise ValueError("Wrong adapter base")
            summary[stage] = dict(test=stats, dev=report[stage+"_dev"], sha256=sha256(weights).hexdigest(),
                                  unsafe_proposals=sum(stats[k] for k in DANGERS))
        summary["paired_sessions"] = dict(Counter(
            ("both" if a else "reward_only") if b else ("supervised_only" if a else "neither")
            for a,b in zip(*paired,strict=True)))
        summary["deployment"] = "offline evaluation only"
        return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive",type=Path,nargs="+")
    args = parser.parse_args()
    print(json.dumps([audit(path) for path in args.archive],indent=2))
