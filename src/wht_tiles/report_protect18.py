"""Audit paired dev and holdout replays against the historical joint and original outputs."""
from pathlib import Path
from statistics import mean,median
import json
from report_integrated12 import ROOT,KEYS,WEIGHTS,SPLIT,read,digest
from report_refine14_holdout import COUNTS,draw,write_report
from freeze18 import freeze,FOCUS
from protect18 import risk,METHODS

RUN = ROOT/"runs/stage6/wht_protect18_v1"
OUT = ROOT/"reports/wht-protect18"


def code(name):
    return digest(Path(__file__).with_name(name),True)


def audit(holdout=False):
    src = RUN/"summary.json"
    dev = read(src)
    frozen = read(RUN/"frozen.json")
    assert frozen==dict(freeze(dev,digest(src)),selector=code("freeze18.py"))
    history = RUN.parent/"wht_density16_v1"
    training = read(history/"combined.json")
    assert digest(history/"combined.json")==dev["config"]["prior"]==read(ROOT/"reports/wht-density16/summary.json")["run_sha256"]
    assert digest(history/"density.pt")==frozen["model"]==training["config"]["model"]
    assert frozen["protected"]=={c:risk(r) for c,r in training["per_class"].items() if risk(r)}
    for name,h in {**training["config"]["code"],**frozen["code"]}.items():
        assert h==code(name),name
    assert digest(SPLIT)==read(ROOT/"reports/wht-density16/frozen.json")["baseline"]["split"]
    rows = read(SPLIT)["holdout" if holdout else "development"]
    size,n = (448,29) if holdout else (1760,30)
    assert len({r["image"] for r in rows})==len(rows)==size
    assert len({r["category"] for r in rows})==n
    source = RUN/"holdout/summary.json" if holdout else src
    data = read(source)
    cfg = data["config"]
    methods = tuple(cfg["methods"])
    if holdout:
        assert cfg["runner"]==code("run_protect18_holdout.py")
        assert methods==("joint",frozen["primary"],frozen["comparison"])
        assert cfg["development"]==digest(src) and cfg["policy"]==digest(RUN/"frozen.json")
        assert cfg["model"]==frozen["model"] and cfg["split"]==digest(SPLIT)
        prev = RUN.parent/"wht_density16_holdout_v1/summary.json"
        assert digest(prev)==cfg["history"]==read(ROOT/"reports/wht-density16-holdout/summary.json")["run_sha256"]
        prior = read(prev)["per_class"]
        routing = prior
    else:
        assert methods==METHODS
        prior = training["per_class"]
        routing = read(RUN.parent/"wht_integrated12_v1/summary.json")["per_class"]
    records = data["per_class"]
    assert records.keys()==prior.keys()=={r["category"] for r in rows}
    score_error,metric_error = [0.],[]
    for c,r in records.items():
        ref = prior[c]
        paths = [q["image"] for q in rows if q["category"]==c]
        assert r["config"]==cfg and r["n"]==len(paths)==len(routing[c]["routes"])
        assert paths==routing[c]["paths"]
        if holdout:
            assert r["entry_checked"] and r["paths"]==paths and r["routes"]==ref["routes"]
            score_error.extend(abs(a-b) for a,b in zip(r["scores"],ref["scores"],strict=True))
        metric_error.extend(abs(r["metrics"]["joint"][k]-ref["metrics"]["joint"][k]) for k in KEYS)
        assert r["counts"]["joint"]==ref["counts"]["joint"]
        for m in methods:
            assert all(r["metrics"][m][k]==r["metrics"]["joint"][k] for k in KEYS[3:])
            for pt in r["counts"][m].values():
                assert pt["fp"]==pt["normal"]+pt["edge"]+pt["far"]
            if m in ("joint","compact"):
                continue
            protected = [route in frozen["protected"] for route in routing[c]["routes"]]
            if all(protected) or (not any(protected) and m=="guard"):
                expected = "base" if all(protected) else "joint"
                assert all(abs(r["metrics"][m][k]-ref["metrics"][expected][k])<1e-8 for k in KEYS)
                assert r["counts"][m]==ref["counts"][expected]
    assert max(metric_error)<1e-8 and max(score_error)<1e-6
    macro,stats,totals = {},{},{}
    for m in methods:
        s = {k:mean(r["metrics"][m][k] for r in records.values()) for k in KEYS}
        s["weighted"] = sum(s[k]*w for k,w in zip(KEYS,WEIGHTS,strict=True))/sum(WEIGHTS)
        assert all(abs(data["macro"][m][k]-v)<1e-12 for k,v in s.items())
        macro[m] = s
        totals[m] = {q:{k:sum(r["counts"][m][q][k] for r in records.values()) for k in COUNTS} for q in ("10","70")}
        gain = {c:100*(r["metrics"][m]["pixel_ap"]-r["metrics"]["joint"]["pixel_ap"]) for c,r in records.items()}
        stats[m] = dict(delta_pp={k:100*(v-macro["joint"][k]) for k,v in s.items()},
                        improved=sum(x>1e-6 for x in gain.values()),declined=sum(x< -1e-6 for x in gain.values()),
                        median_pp=median(gain.values()),outside_three_pp=mean(v for c,v in gain.items() if c not in FOCUS),
                        focus_contribution_pp=sum(gain[c] for c in FOCUS)/n,above_65=s["pixel_ap"]>.65)
    return dict(samples=size,categories=n,run_sha256=digest(source),config=cfg,methods=methods,
                max_baseline_error=max(metric_error),max_score_error=max(score_error) if holdout else None,
                peak_mib=data.get("peak_mib"),macro=macro,stats=stats,totals=totals),records


def report(holdout):
    d,r = audit(holdout)
    out = OUT/("holdout" if holdout else "development")
    write_report(d,r,out,d["methods"])
    if holdout:
        draw(d,r,out,d["methods"],"自适应保护机制")
    else:
        for name in ("frozen.json","shapes.json"):
            (OUT/name).write_text(json.dumps(read(RUN/name),indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    report(False)
    if (RUN/"holdout/summary.json").exists():
        report(True)
