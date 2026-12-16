"""Recompute all means, check every route and compare with pre-integration estimates."""
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import tarfile

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT/"runs/stage6/wht_integrated12_v1"
OUT = ROOT/"reports/wht-integrated12"
FROZEN = ROOT/"reports/wht-surface-60/frozen.json"
SPLIT = ROOT.parent/"项目记录/第二阶段/验证划分.json"
LABELS = {"infusion_bottle_bottom5":"输液瓶底","ceramic_wafer":"陶瓷片",
          "air_conditioner_filter":"空调滤网","wafer2":"晶圆"}
KEYS = ("pixel_ap","pixel_f1","pixel_aupro","image_ap","image_f1")
WEIGHTS = (13,13,6,9,9)
VERSIONS = ("original","integrated")


def read(path):
    return json.loads(path.read_bytes())


def digest(path,code=False):
    blob = path.read_bytes()
    return sha256(blob.replace(b"\r\n",b"\n") if code else blob).hexdigest()


def targets():
    prior = read(ROOT/"reports/wht-heatmap/summary.json")["per_class"]
    expected = {c:v["combined"]["scores"]["new"] for c,v in prior.items()}
    expected["ceramic_wafer"] = read(ROOT/"reports/wht-shortcrack/summary.json")["summary"]["all"]["protected"]
    with (ROOT/"reports/wht-match8/metrics.csv").open(encoding="utf8") as f:
        wafer, = [r for r in csv.DictReader(f) if (r["product"],r["split"],r["method"])==("wafer2","full","joint")]
    expected["wafer2"] = dict(pixel_ap=float(wafer["pixel_ap_pct"])/100,
                              pixel_f1=float(wafer["pixel_f1_pct"])/100,
                              pixel_aupro=float(wafer["aupro_pct"])/100)
    assert set(expected)==set(LABELS)
    return expected


def audit():
    data = read(RUN/"summary.json")
    cfg = data["config"]
    assert cfg["recipe"]==digest(FROZEN) and cfg["split"]==digest(SPLIT)
    assert set(cfg["targets"])==set(LABELS)
    for name,h in cfg["code"].items():
        assert digest(Path(__file__).with_name(name),True)==h,name
    split = read(SPLIT)
    dev = split["development"]
    paths = {r["image"] for r in dev}
    assert len(paths)==len(dev)==1760 and paths.isdisjoint(r["image"] for r in split["holdout"])
    expected = targets()
    records = data["per_class"]
    assert len(records)==30 and records.keys()=={r["category"] for r in dev}
    by_class = {}
    route_counts = Counter()
    replay_errors,score_errors = [],[]
    with tarfile.open(RUN.parent/"wht_global30_v4/global.tar.gz") as archive:
        for c,r in records.items():
            old = json.load(archive.extractfile("development/"+c+".json"))
            assert r["config"]==cfg and r["entry_checked"] and old["config"]["base"]==cfg["recipe"]
            assert [q["image"] for q in dev if q["category"]==c]==r["paths"]==old["paths"]
            assert r["routes"]==old["routes"]
            n = len(r["paths"])
            assert n==len(r["scores"])==len(r["routes"])==len(r["changed"])
            for route,changed in zip(r["routes"],r["changed"],strict=True):
                if route in LABELS:
                    assert route==c
                    route_counts[route]+=1
                else:
                    assert not changed
            score_errors.extend(abs(a-b) for a,b in zip(r["scores"],old["scores"],strict=True))
            a,b = [r["metrics"][name] for name in VERSIONS]
            assert all(a[k]==b[k] for k in KEYS[3:])
            replay_errors.extend(abs(a[k]-old["metrics"]["previous"][k]) for k in KEYS)
            if c not in LABELS:
                assert a==b and not any(r["changed"])
            errors = {k:(b[k]-expected[c][k])*100 for k in KEYS[:3]} if c in LABELS else {}
            by_class[c] = dict(n=n,changed=sum(r["changed"]),metrics=r["metrics"],points=r["points"],
                               delta_pp={k:100*(b[k]-a[k]) for k in KEYS},vs_prior_pp=errors)
    assert max(replay_errors)<1e-5 and max(score_errors)<1e-6
    assert {c:by_class[c]["n"] for c in LABELS}==dict(route_counts)
    macro = {}
    totals = {}
    for name in VERSIONS:
        row = {k:mean(r["metrics"][name][k] for r in records.values()) for k in KEYS}
        row["weighted"] = sum(row[k]*w for k,w in zip(KEYS,WEIGHTS,strict=True))/sum(WEIGHTS)
        assert all(abs(data["macro"][name][k]-v)<1e-12 for k,v in row.items())
        macro[name] = row
        points = [r["points"][name] for r in records.values()]
        totals[name] = {k:sum(p[k] for p in points) for k in ("fp","normal_fp","missed")}
        totals[name]["sizes"] = [[sum(p["sizes"][j][i] for p in points) for i in range(2)] for j in range(3)]
    prior = read(ROOT/"reports/wht-match8/audit.json")["estimated_dev30_if_other_routes_unchanged"]
    estimate = {k:v["after"] for k,v in prior.items()}
    return dict(config=cfg,run_sha256=digest(RUN/"summary.json"),samples=len(dev),categories=len(records),
                routed=dict(route_counts),changed=sum(r["changed"] for r in by_class.values()),
                max_baseline_error=max(replay_errors),max_score_error=max(score_errors),
                peak_mib=data["peak_mib"],macro=macro,totals70=totals,estimate=estimate,
                vs_estimate_pp={k:100*(macro["integrated"][k]-v) for k,v in estimate.items()},
                per_class=by_class)


def report():
    d = audit()
    OUT.mkdir(exist_ok=True,parents=True)
    (OUT/"summary.json").write_text(json.dumps(d,indent=2,allow_nan=False)+"\n",encoding="utf8")
    with (OUT/"per_class.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer = csv.writer(f,lineterminator="\n")
        writer.writerow(["category","n","changed",*[name+"_"+k+"_pct" for name in VERSIONS for k in KEYS],
                         *[k+"_gain_pp" for k in KEYS[:3]],*[name+"_"+k+"70" for name in VERSIONS
                         for k in ("fp","normal_fp","missed")]])
        for c,r in d["per_class"].items():
            writer.writerow([c,r["n"],r["changed"],*[r["metrics"][name][k]*100 for name in VERSIONS for k in KEYS],
                             *[r["delta_pp"][k] for k in KEYS[:3]],*[r["points"][name][k] for name in VERSIONS
                             for k in ("fp","normal_fp","missed")]])
    for k in ("run_sha256","max_baseline_error","max_score_error","routed","changed","peak_mib","macro",
              "totals70","vs_estimate_pp"):
        print(k,d[k])
    for c in LABELS:
        r = d["per_class"][c]
        print(c,r["changed"],r["delta_pp"],r["vs_prior_pp"])


if __name__=="__main__":
    report()
