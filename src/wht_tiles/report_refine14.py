"""Reproduce macro scores, robustness checks and FP breakdown from server results."""
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import mean,median
from report_integrated12 import ROOT,KEYS,SPLIT,WEIGHTS,read,digest

RUN = ROOT/"runs/stage6/wht_refine14_v1"
OUT = ROOT/"reports/wht-refine14"
METHODS = ("base","prior","anchor","appearance","joint","gated","balanced","mild","midrange")
COUNTS = ("fp","normal","edge","far","missed")


def audit(data,prior,methods=METHODS):
    records = data["per_class"]
    assert records.keys()==prior["per_class"].keys() and len(records)==30
    assert sum(r["n"] for r in records.values())==1760
    assert data["config"]["dev"]==prior["run_sha256"]
    assert digest(SPLIT)==prior["config"]["split"]
    for name,value in data["config"]["code"].items():
        assert digest(Path(__file__).with_name(name),True)==value,name
    for c,r in records.items():
        assert r["config"]==data["config"] and set(r["metrics"])==set(methods)
        ref = prior["per_class"][c]
        assert ref["n"]==r["n"]
        for k in KEYS:
            assert abs(r["metrics"]["base"][k]-ref["metrics"]["integrated"][k])<1e-8
        for m in methods:
            assert all(r["metrics"][m][k]==r["metrics"]["base"][k] for k in KEYS[3:])
            for counts in r["counts"][m].values():
                assert counts["fp"]==counts["normal"]+counts["edge"]+counts["far"]
                assert all(0<=counts[k] for k in COUNTS)
        assert r["counts"]["base"]["70"]["fp"]==ref["points"]["integrated"]["fp"]
    macro,totals,stats = {},{},{}
    for m in methods:
        row = {k:mean(r["metrics"][m][k] for r in records.values()) for k in KEYS}
        row["weighted"] = sum(w*row[k] for k,w in zip(KEYS,WEIGHTS,strict=True))/sum(WEIGHTS)
        assert all(abs(data["macro"][m][k]-v)<1e-12 for k,v in row.items())
        macro[m] = row
        totals[m] = {q:dict(sum((Counter(r["counts"][m][q]) for r in records.values()),Counter()))
                     for q in ("10","70")}
        deltas = {k:100*(v-macro["base"][k]) for k,v in row.items()}
        def gain(c,k="pixel_ap"):
            metrics = records[c]["metrics"]
            return (metrics[m][k]-metrics["base"][k])*100
        order = sorted(records,key=gain)
        gains = [gain(c) for c in order]
        trimmed = mean(gains[:-2])
        improved = sum(v>0 for v in gains)
        eligible = (deltas["pixel_ap"]>=.3 and deltas["pixel_f1"]>=0 and
                    deltas["pixel_aupro"]>=-.2 and improved>=16 and trimmed>0)
        stats[m] = dict(delta_pp=deltas,ap_improved=improved,ap_decreased=sum(v<0 for v in gains),
                        both_improved=sum(gain(c)>0 and gain(c,"pixel_f1")>0 for c in order),
                        median_ap_pp=median(gains),without_top_two_pp=trimmed,
                        without_small_pp=mean(gain(c) for c in order if records[c]["n"]>=20),
                        best_two=order[-2:],worst_two=order[:2],eligible=eligible)
    return dict(config=data["config"],macro=macro,stats=stats,totals=totals)


def main():
    source = RUN/"final.json"
    data = read(source)
    for filename,h,n in (("summary.json","first_sha256",5),("combined.json","combined_sha256",7)):
        first = RUN/filename
        assert data["config"][h]==digest(first)
        for c,r in read(first)["per_class"].items():
            for name in METHODS[:n]:
                for key in ("metrics","counts"):
                    assert r[key][name]==data["per_class"][c][key][name]
    summary = audit(data,read(ROOT/"reports/wht-integrated12/summary.json"))
    summary["run_sha256"] = digest(source)
    OUT.mkdir(exist_ok=True,parents=True)
    (OUT/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n",encoding="utf8")
    eligible = [m for m in METHODS if summary["stats"][m]["eligible"]]
    selected = max(eligible,key=lambda m:summary["stats"][m]["without_top_two_pp"],default="base")
    assert selected=="mild"
    frozen = dict(selected=selected,entry="conserve14.predict",development_sha256=summary["run_sha256"],
                  baseline=read(ROOT/"reports/wht-integrated12/summary.json")["config"],
                  code={k:v for k,v in summary["config"]["code"].items()
                        if k in ("refine14.py","guard14.py","conserve14.py")})
    (OUT/"frozen.json").write_text(json.dumps(frozen,indent=2)+"\n",encoding="utf8")
    write_csv(OUT,data,METHODS)
    print(summary["run_sha256"])
    for m in METHODS:
        print(m,[round(100*v,4) for v in summary["macro"][m].values()])
        print(summary["stats"][m])
        print(summary["totals"][m])


def write_csv(out,data,methods):
    with (out/"per_class.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer = csv.writer(f,lineterminator="\n")
        writer.writerow(["category","n","variant",*[k+"_pct" for k in KEYS],
                         *[k+"_delta_pp" for k in KEYS[:3]],*[k+q for q in ("10","70") for k in COUNTS]])
        for c,r in data["per_class"].items():
            for m in methods:
                row = r["metrics"][m]
                writer.writerow([c,r["n"],m,*[100*row[k] for k in KEYS],
                                 *[100*(row[k]-r["metrics"]["base"][k]) for k in KEYS[:3]],
                                 *[r["counts"][m][q][k] for q in ("10","70") for k in COUNTS]])


if __name__=="__main__":
    main()
