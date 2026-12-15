"""Verify the full paired development run and publish results without data or model weights."""
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT/"runs/stage6/wht_multi10_v1"
OUT = ROOT/"reports/wht-multi10"
METHODS = ("A","B1","B2","C1","C2","C3")
METRICS = ("pixel_ap","pixel_f1","pixel_aupro","image_ap","image_f1")
WEIGHTS = (13,13,6,9,9)


def read(p):
    return json.loads(p.read_bytes())


def digest(p,code=False):
    data = p.read_bytes()
    return sha256(data.replace(b"\r\n",b"\n") if code else data).hexdigest()


def audit_inputs(run=RUN, *, layers=False):
    src = ROOT.parent/"项目记录/第二阶段/验证划分.json"
    split = read(src)
    manifest = read(run/"manifest.json")
    assert manifest["split"]==digest(src)
    assert manifest["recipe"]==digest(ROOT/"reports/wht-surface-60/frozen.json")
    assert manifest["fit"]==digest(run/"fit.json")
    fit = read(run/"fit.json")
    assert fit["templates"]==652
    if layers:
        assert fit["config"]["code"]==manifest["code"]["layers11_bank.py"]
        prev = read(ROOT/"reports/wht-multi10/summary.json")
        assert manifest["parent"]==prev["summary_sha256"]
        assert [s["patches"] for s in fit["scales"]]==prev["fit"]["patches"]
        for s in fit["scales"]:
            assert s["ratio"]==s["deep"][0]/s["detail"][0]>0
    else:
        assert fit["excluded_identical"] and min(fit["tau"])>0
        assert fit["code"]==manifest["code"]["multi10_distance.py"]
    assert list(METHODS)==manifest["methods"]
    for name,h in manifest["code"].items():
        assert digest(Path(__file__).with_name(name),True)==h,name
    paths = manifest["paths"]
    assert len(paths)==len(set(paths))==1760
    assert set(paths)=={r["image"] for r in split["development"]}
    assert set(paths).isdisjoint(r["image"] for r in split["holdout"])
    return manifest,Counter(r["category"] for r in split["development"])


def audit(run=RUN, *, layers=False):
    manifest,counts = audit_inputs(run,layers=layers)
    data = read(run/"summary.json")
    assert data["config"]["manifest"]==digest(run/"manifest.json")
    scorer = "layers11_study.py" if layers else "multi10_score.py"
    assert data["config"]["score"]==digest(Path(__file__).with_name(scorer),True)
    assert data["fit"]==read(run/"fit.json")
    old = read(ROOT/"reports/wht-global-30/summary.json")
    assert old["config"]["split"]==manifest["split"] and old["config"]["base"]==manifest["recipe"]
    records = data["per_class"]
    assert len(records)==30 and records.keys()==counts.keys()
    for c,r in records.items():
        assert r["config"]==data["config"] and r["count"]==counts[c]
        assert r["max_score_err"]<1e-6 and max(r["errors"].values())<1e-5
        assert list(r["metrics"])==list(r["points"])==list(METHODS)
        a = r["metrics"]["A"]
        for k in METRICS:
            assert abs(a[k]-old["development"]["per_class"][c]["previous"][k])<1e-5,(c,k)
        for m in METHODS:
            v,p = r["metrics"][m],r["points"][m]
            assert all(0<=v[k]<=1 for k in METRICS)
            assert all(v[k]==a[k] for k in ("image_ap","image_f1"))
            assert p["normal_fp"]<=p["fp"] and p["tp"]==sum(t for t,n in p["sizes"])
            assert [n for t,n in p["sizes"]]==[n for t,n in r["points"]["A"]["sizes"]]
    for m in METHODS:
        v = data["macro"][m]
        for k in METRICS:
            assert abs(mean(r["metrics"][m][k] for r in records.values())-v[k])<1e-10
        assert abs(sum(v[k]*w for k,w in zip(METRICS,WEIGHTS,strict=True))/50-v["weighted"])<1e-10
    return manifest,data


def differences(r,m):
    return [(r["metrics"][m][k]-r["metrics"]["A"][k])*100 for k in METRICS[:3]]


def report(run=RUN,out=OUT, *, layers=False):
    cfg,data = audit(run,layers=layers)
    records = data["per_class"]
    out.mkdir(exist_ok=True,parents=True)
    results = {}
    with (out/"per_class.csv").open("w",encoding="utf-8",newline="") as f:
        writer = csv.writer(f,lineterminator="\n")
        writer.writerow(["category","n","method",*[k+"_pct" for k in METRICS],
                         "ap_gain_pp","f1_gain_pp","aupro_gain_pp","fp70","normal_fp70",
                         "missed70","threshold70","tp70","small_hits","small_area",
                         "middle_hits","middle_area","large_hits","large_area"])
        for c,r in sorted(records.items()):
            for m in METHODS:
                p = r["points"][m]
                writer.writerow([c,r["count"],m,*[r["metrics"][m][k]*100 for k in METRICS],
                    *differences(r,m),p["fp"],p["normal_fp"],p["missed"],p["threshold"],p["tp"],
                    *[v for size in p["sizes"] for v in size]])
    for m,v in data["macro"].items():
        deltas = {c:differences(r,m) for c,r in records.items()}
        ap,f1,pro = zip(*deltas.values())
        points = [r["points"][m] for r in records.values()]
        sizes = [[sum(p["sizes"][j][i] for p in points) for i in range(2)] for j in range(3)]
        eligible = (mean(ap)>=.3 and mean(f1)>=0 and mean(pro)>=0 and
                    sum(a>0 for a in ap)>=16 and min(ap)>=-2)
        summary = dict(**{k+"_pct":100*x for k,x in v.items()},ap_gain_pp=mean(ap),
                       f1_gain_pp=mean(f1),aupro_gain_pp=mean(pro),median_ap_gain_pp=median(ap),
                       ap_wins=sum(a>0 for a in ap),f1_wins=sum(x>0 for x in f1),
                       both_wins=sum(a>0 and b>0 for a,b in zip(ap,f1)),
                       worst_delta_pp=min(ap),without_best_pp=(sum(ap)-max(ap))/29,
                       without_webbing_pp=(sum(ap)-deltas["webbing"][0])/29,
                       size_hits_and_area70=sizes,eligible=eligible,
                       **{k+"70":sum(p[k] for p in points) for k in ("fp","normal_fp","missed")})
        results[m] = summary
        print(m,[round(x,4) if isinstance(x,float) else x for x in summary.values()])
    cfg = {k:v for k,v in cfg.items() if k!="paths"}
    summary = dict(inputs=cfg,fit=data["fit"],run=data["config"],summary_sha256=digest(run/"summary.json"),
                   image_count=sum(r["count"] for r in records.values()),classes=len(records),
                   **({"peak_mib":data["peak_mib"]} if layers else
                      dict(duplicated=sum(r["dedup"] for r in records.values()),
                           fallback=sum(r["fallback"] for r in records.values()))),
                   max_errors={k:max(r["errors"][k] for r in records.values()) for k in METRICS},
                   max_score_error=max(r["max_score_err"] for r in records.values()),
                   mean_weights_alignment_gate=[[sum(r["stats"][j][i]*r["count"] for r in records.values())/1760
                                                for i in range(5)] for j in range(2)],methods=results)
    if layers:
        summary["layer_stats"] = [dict(zip(("consensus_weight","adaptive_weight","aligned_above_deep",
                                               "deep","scaled_detail"),values,strict=True))
                                  for values in summary.pop("mean_weights_alignment_gate")]
    (out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    report()
