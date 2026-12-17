"""Audit training provenance, exact development replay and category sensitivity."""
from collections import Counter
import json
from pathlib import Path
from statistics import mean
from report_integrated12 import ROOT,SPLIT,KEYS,read,digest
from report_refine14 import audit,write_csv
from density16 import METHODS
from agreement16 import EXTRA

RUN = ROOT/"runs/stage6/wht_density16_v1"
OUT = ROOT/"reports/wht-density16"


def check_training():
    meta = read(RUN/"fit.json")
    assert digest(RUN/"density.pt")==meta["model"]
    assert digest(RUN/"manifest.json")==meta["manifest"]
    manifest = read(RUN/"manifest.json")
    assert manifest["code"]==meta["code"]["density16_features.py"]
    assert manifest["groups"].keys()==meta["groups"].keys() and len(meta["groups"])==30
    assert manifest["budget"]==meta["budget"] and manifest["seed"]==meta["seed"]
    hashes = Counter()
    found = set()
    root = ROOT.parent/"Omni-AD-30-release"
    for c,entry in manifest["groups"].items():
        assert len(entry["files"])==meta["groups"][c]["n"]
        for name,h in entry["files"].items():
            assert Path(name).parts[:3]==(c,"train","good")
            assert digest(root/name)==h
            found.add(name)
            hashes[h]+=1
    assert len(found)==2252 and found=={p.relative_to(root).as_posix() for p in root.glob("*/train/good/*.png")}
    split = read(SPLIT)["development"]
    assert found.isdisjoint(r["image"] for r in split)
    duplicates = sum(digest(root/r["image"]) in hashes for r in split)
    return dict(images=len(found),distinct_sha256=len(hashes),identical_development=duplicates,
                patches=len(meta["groups"])*meta["budget"],components=meta["components"],steps=meta["steps"],
                seed=meta["seed"],bytes=meta["size"],fit_seconds=meta["seconds"],peak_mib=meta["peak_mib"],
                manifest=meta["manifest"])


def main():
    source = RUN/"combined.json"
    data = read(source)
    methods = METHODS+EXTRA
    original = read(RUN/"summary.json")
    assert data["config"]["first"]==digest(RUN/"summary.json")
    prior = read(ROOT/"reports/wht-integrated12/summary.json")
    cfg = data["config"]
    assert cfg["fit"]==digest(RUN/"fit.json") and cfg["model"]==digest(RUN/"density.pt")
    archived = RUN.parent/"wht_refine14_v1/final.json"
    assert cfg["cache"]==digest(archived)
    cache = read(archived)
    for c,r in data["per_class"].items():
        assert r["counts"]["base"]==cache["per_class"][c]["counts"]["base"]
        for k in ("metrics","counts"):
            for m in METHODS:
                assert r[k][m]==original["per_class"][c][k][m]
    summary = audit(data,prior,methods)
    summary.update(training=check_training(),run_sha256=digest(source),
                   peak_mib=max(original["peak_mib"],data["peak_mib"]))
    assert summary["training"]["identical_development"]==0
    for m in methods:
        s = summary["stats"][m]
        gains = {c:100*(r["metrics"][m]["pixel_ap"]-r["metrics"]["base"]["pixel_ap"])
                 for c,r in data["per_class"].items()}
        s["without_webbing_pp"] = mean(v for c,v in gains.items() if c!="webbing")
        s["worst_pp"] = min(gains.values())
        print(m,[round(v*100,4) for v in summary["macro"][m].values()])
        print(s)
        print(summary["totals"][m])
    print(summary["run_sha256"],summary["training"])
    OUT.mkdir(exist_ok=True,parents=True)
    (OUT/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n",encoding="utf8")
    write_csv(OUT,data,methods)
    eligible = [m for m in methods if summary["stats"][m]["eligible"]]
    stable = [m for m in eligible if summary["stats"][m]["worst_pp"]>=-1 and
              summary["totals"][m]["70"]["fp"]<=summary["totals"]["base"]["70"]["fp"]]
    peak = max(eligible,key=lambda m:summary["macro"][m]["pixel_ap"],default="base")
    robust = max(stable,key=lambda m:summary["stats"][m]["without_top_two_pp"],default="base")
    frozen = dict(accuracy=peak,conservative=robust,development=summary["run_sha256"],model=cfg["model"],
                  baseline=prior["config"],entry={m:("agreement16" if m in EXTRA else "density16")+".predict"
                                                  for m in sorted({peak,robust})},code=cfg["code"])
    (OUT/"frozen.json").write_text(json.dumps(frozen,indent=2)+"\n",encoding="utf8")
    print("frozen",peak,robust)


if __name__=="__main__":
    main()
