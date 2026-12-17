"""Check the exact holdout population, predictions, and threshold before rounding."""
import csv
import json
from html import escape
from pathlib import Path
from statistics import mean,median
from report_integrated12 import ROOT,SPLIT,KEYS,WEIGHTS,digest,read
from plot_multi10 import color

RUN = ROOT/"runs/stage6/wht_refine14_holdout_v1"
OUT = ROOT/"reports/wht-refine14-holdout"
METHODS = ("base","mild","gated")
COUNTS = ("fp","normal","edge","far","missed")


def differences(records,method):
    changes = {c:{k:100*(r["metrics"][method][k]-r["metrics"]["base"][k])
                  for k in KEYS[:3]} for c,r in records.items()}
    ordered = sorted(changes,key=lambda c:changes[c]["pixel_ap"])
    gain = [changes[c]["pixel_ap"] for c in ordered]
    return dict(improved=sum(x>0 for x in gain),declined=sum(x<0 for x in gain),
                both_up=sum(v["pixel_ap"]>0 and v["pixel_f1"]>0 for v in changes.values()),
                median_pp=median(gain),without_top_two_pp=mean(gain[:-2]),
                best=ordered[-3:][::-1],worst=ordered[:3],
                without_tiny_pp=mean(changes[c]["pixel_ap"] for c in ordered if records[c]["n"]>=10))


def audit(run=RUN,methods=METHODS,threshold=62,trial="refine14"):
    source = run/"summary.json"
    result = read(source)
    cfg = result["config"]
    prior = run.parent/"wht_integrated12_holdout_v1/summary.json"
    report = ROOT/"reports"/("wht-"+trial)
    frozen = read(report/"frozen.json")
    dev = read(report/"summary.json")
    assert cfg["history"]==digest(prior)==read(ROOT/"reports/wht-integrated12-holdout/summary.json")["run_sha256"]
    fingerprint = frozen.get("development_sha256",frozen.get("development"))
    assert cfg["development"]==dev["run_sha256"]==fingerprint
    assert cfg["code"]==dev["config"]["code"]
    assert all(cfg["code"][k]==v for k,v in frozen["code"].items())
    assert cfg["runner"]==digest(Path(__file__).with_name(f"run_{trial}_holdout.py"),True)
    assert tuple(cfg["methods"])==methods
    old = read(prior)
    assert all(old["config"][k]==v for k,v in frozen["baseline"].items())
    for name,h in {**cfg["code"],**frozen["baseline"]["code"]}.items():
        assert digest(Path(__file__).with_name(name),True)==h,name
    assert digest(SPLIT)==cfg["split"]==old["config"]["split"]
    split = read(SPLIT)
    rows = split["holdout"]
    paths = {r["image"] for r in rows}
    records = result["per_class"]
    assert len(paths)==len(rows)==448 and paths.isdisjoint(r["image"] for r in split["development"])
    assert len(records)==29 and records.keys()==old["per_class"].keys()=={r["category"] for r in rows}
    baseline_errors,score_errors = [],[]
    for c,r in records.items():
        ref = old["per_class"][c]
        assert r["entry_checked"] and r["config"]==cfg
        assert r["paths"]==ref["paths"]==[q["image"] for q in rows if q["category"]==c]
        assert r["n"]==len(r["paths"])==len(r["scores"])==len(r["routes"])
        assert r["routes"]==ref["routes"]
        score_errors.extend(abs(a-b) for a,b in zip(r["scores"],ref["scores"],strict=True))
        baseline_errors.extend(abs(r["metrics"]["base"][k]-ref["metrics"]["integrated"][k]) for k in KEYS)
        for m in methods:
            assert all(0<=r["metrics"][m][k]<=1 for k in KEYS)
            assert all(r["metrics"][m][k]==r["metrics"]["base"][k] for k in KEYS[3:])
            for q in ("10","70"):
                point = r["counts"][m][q]
                assert point["fp"]==sum(point[k] for k in ("normal","edge","far"))
        for k in ("fp","normal","missed"):
            assert r["counts"]["base"]["70"][k]==ref["points"]["integrated"]["normal_fp" if k=="normal" else k]
    assert max(baseline_errors)<1e-8 and max(score_errors)<1e-6
    macro,totals,stats = {},{},{}
    for m in methods:
        scores = {k:mean(r["metrics"][m][k] for r in records.values()) for k in KEYS}
        scores["weighted"] = sum(w*scores[k] for w,k in zip(WEIGHTS,KEYS,strict=True))/sum(WEIGHTS)
        assert all(abs(result["macro"][m][k]-v)<1e-12 for k,v in scores.items())
        macro[m] = scores
        totals[m] = {q:{k:sum(r["counts"][m][q][k] for r in records.values()) for k in COUNTS}
                     for q in ("10","70")}
        if m!="base":
            stats[m] = differences(records,m)
            stats[m][f"above_{threshold}"] = scores["pixel_ap"]>threshold/100
            stats[m][f"gap_to_{threshold}_pp"] = 100*(scores["pixel_ap"]-threshold/100)
            stats[m]["delta_pp"] = {k:100*(v-macro["base"][k]) for k,v in scores.items()}
    return dict(samples=len(paths),categories=len(records),run_sha256=digest(source),config=cfg,
                max_baseline_error=max(baseline_errors),max_score_error=max(score_errors),
                macro=macro,stats=stats,totals=totals,peak_mib=result["peak_mib"]),records


def draw(d,records,out=OUT,methods=METHODS,title="两种颜色纹理修正方案"):
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1180" height="1340" viewBox="0 0 1180 1340">',
           '<rect width="1180" height="1340" fill="white"/>',
           '<g font-family="Segoe UI, Microsoft YaHei, sans-serif">']

    def label(x,y,s,size=16,anchor="middle",ink="#193347",bold=False):
        svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
                   f'font-weight="{700 if bold else 400}" fill="{ink}">{escape(str(s))}</text>')

    label(32,46,title+"  /  历史保留图复测",28,"start",bold=True)
    label(1145,44,"29 类等权平均   ·   448 张",17,"end")
    baseline = methods[0]
    labels = ("统一版" if baseline=="base" else baseline,*methods[1:])
    for i,name in enumerate(methods):
        label(32+380*i,98,f'{labels[i]}   AP  {100*d["macro"][name]["pixel_ap"]:.4f}%',
              23,"start",bold=True)
    label(32,141,f"{labels[0]}列为百分数，{labels[1]} 和 {labels[2]} 列为相对{labels[0]}的变化（百分点）。",16,"start")
    label(1138,141,"绿色为提升，橙色为下降",16,"end")
    label(32,214,"类别",16,"start",bold=True)
    label(248,214,"张数",bold=True)
    for j,k in enumerate(("像素 AP","像素 F1","AUPRO")):
        x = 282+292*j
        label(x+137,181,k,18,bold=True)
        for i,name in enumerate(labels):
            label(x+45+92*i,214,name,bold=True)
    order = sorted(records,key=lambda c:records[c]["metrics"][baseline]["pixel_ap"])
    for i,c in enumerate([None]+order):
        y = 226+35*i
        row = records[c]["metrics"] if c else d["macro"]
        label(32,y+22,c or "29 类平均",15,"start",bold=not c)
        label(248,y+22,records[c]["n"] if c else d["samples"],15,bold=not c)
        for j,k in enumerate(KEYS[:3]):
            for t,m in enumerate(methods):
                x = 282+292*j+92*t
                v = 100*(row[m][k]-row[baseline][k]) if t else 100*row[m][k]
                bg,fg = color(v) if t else ("#e0eaf1","#193347")
                svg.append(f'<rect x="{x}" y="{y}" width="90" height="32" rx="3" fill="{bg}"/>')
                shown = "0.00" if abs(v)<.005 else (f"{v:+.2f}" if t else f"{v:.2f}")
                label(x+45,y+22,shown,16,ink=fg,bold=not c)
    label(32,1311,f"按{labels[0]}像素 AP 升序排列。历史保留图已多次使用，结果仅供同批比较。",15,"start")
    svg.append("</g></svg>")
    (out/"comparison.svg").write_text("\n".join(svg)+"\n",encoding="utf8")


def main():
    d,records = audit()
    write_report(d,records,OUT,METHODS)
    draw(d,records)


def write_report(d,records,out,methods):
    out.mkdir(exist_ok=True,parents=True)
    (out/"summary.json").write_text(json.dumps(d,indent=2,allow_nan=False)+"\n",encoding="utf8")
    with (out/"per_class.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer = csv.writer(f,lineterminator="\n")
        writer.writerow(["category","n","method",*[k+"_pct" for k in KEYS],
                         *[k+"_delta_pp" for k in KEYS[:3]],*[k+q for q in ("10","70") for k in COUNTS]])
        for c,r in records.items():
            for m in methods:
                row = r["metrics"][m]
                writer.writerow([c,r["n"],m,*[100*row[k] for k in KEYS],
                                 *[100*(row[k]-r["metrics"][methods[0]][k]) for k in KEYS[:3]],
                                 *[r["counts"][m][q][k] for q in ("10","70") for k in COUNTS]])
    for k in ("run_sha256","max_baseline_error","max_score_error","peak_mib","macro","stats","totals"):
        print(k,d[k])
    for c,r in records.items():
        print(c,r["n"],*[round(100*r["metrics"][m]["pixel_ap"],3) for m in methods])


if __name__=="__main__":
    main()
