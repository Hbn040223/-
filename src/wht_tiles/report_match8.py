"""Audit GPU and CPU output provenance, emit compact per-product metrics for the team."""
from pathlib import Path
from hashlib import sha256
import csv
import json

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT/"runs/stage6/wht_match8_v1"
OUT = ROOT/"reports/wht-match8"
SPLIT = ROOT.parent/"项目记录/第二阶段/验证划分.json"
LABELS = {"wafer2":"晶圆","iron_lattice":"铁网","chip1":"芯片"}


def read(path):
    return json.loads(path.read_bytes())


def code_hash(name):
    return sha256(Path(__file__).with_name(name).read_bytes().replace(b"\r\n",b"\n")).hexdigest()


def audit():
    manifest = read(HERE/"manifest.json")
    cfg = manifest["config"]
    assert cfg["split"] == sha256(SPLIT.read_bytes()).hexdigest()
    assert cfg["recipe"] == sha256((ROOT/"reports/wht-surface-60/frozen.json").read_bytes()).hexdigest()
    split = read(SPLIT)
    paths = manifest["paths"]
    expected = {r["image"] for r in split["development"] if r["category"] in LABELS}
    assert len(paths)==len(set(paths))==376 and set(paths)==expected
    assert expected.isdisjoint(r["image"] for r in split["holdout"])
    pilot,full,extra = [read(HERE/name) for name in ("pilot.json","full.json","match8plus.json")]
    control = read(HERE/"control.json")
    assert control["source"]==sha256((HERE/"match8plus.json").read_bytes()).hexdigest()
    assert control["code"]==code_hash("match8_control.py")
    assert control["count"]==full["products"]["wafer2"]["count"]==199
    assert set(control["metrics"])=={"base_resize","robust_resize","base_axial","base_joint"}
    assert set(full["products"])==set(extra["products"])==set(pilot["products"])==set(LABELS)
    assert cfg==full["config"]==pilot["config"]==extra["config"]
    assert code_hash("shortcrack_metrics.py")==full["helpers"]==pilot["helpers"]
    assert code_hash("match8_metrics.py")==full["scorer"]==pilot["scorer"]
    for name,digest in {**cfg["code"], **extra["code"]}.items():
        assert code_hash(name)==digest,name
    for product,records in full["products"].items():
        assert max(records["errors"].values())<1.e-4
        result = extra["products"][product]
        ids = [i for i,p in enumerate(paths) if p.split("/")[0]==product]
        assert ids==[r["index"] for r in records["records"]]==[r["index"] for r in result["records"]]
        assert result["pilot"]["count"]==20
        assert result["extra"]["count"]==len(ids)-20
        for phase,run in [("pilot",pilot),("full",full)]:
            for name in ("baseline","robust"):
                assert result[phase]["metrics"][name]==run["products"][product]["metrics"][name]
    return pilot["products"],full["products"],extra["products"],control["metrics"]


def estimate(local):
    """Combine only disjoint category deltas. This does not check routing on the other classes."""
    prior = read(ROOT/"reports/wht-heatmap/summary.json")
    ceramic = read(ROOT/"reports/wht-shortcrack/summary.json")
    cfg = read(HERE/"manifest.json")["config"]
    assert prior["config"]["base"]==ceramic["config"]["recipe"]==cfg["recipe"]
    assert prior["config"]["split"]==ceramic["config"]["split"]==cfg["split"]
    assert ceramic["config"]["parent"]==prior["server_report"]
    assert not set(prior["per_class"]).intersection(LABELS)
    crack = ceramic["summary"]["all"]
    wafer = local["wafer2"]["full"]["metrics"]
    estimate = {}
    for k in ("pixel_ap","pixel_f1","pixel_aupro"):
        assert crack["long"][k]==prior["per_class"]["ceramic_wafer"]["combined"]["scores"]["new"][k]
        before = prior["full30"]["new"][k]+(crack["protected"][k]-crack["long"][k])/30
        estimate[k] = dict(before=before,after=before+(wafer["joint"][k]-wafer["baseline"][k])/30)
    return estimate


def build():
    pilot,full,local,control = audit()
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/"metrics.csv").open("w",encoding="utf-8",newline="") as f:
        writer = csv.writer(f,lineterminator="\n")
        writer.writerow(["product","split","n","method","pixel_ap_pct","pixel_f1_pct","aupro_pct",
                         "gain_pp","fp70","normal_fp70","missed_defect_images70","threshold70"])
        for product in LABELS:
            for phase,run in (("pilot",pilot),("extra",None),("full",full)):
                group = local[product][phase]
                methods = {} if run is None else run[product]["metrics"].copy()
                methods.update(group["metrics"])
                if product=="wafer2" and phase=="full":
                    methods.update(control)
                for name,measure in methods.items():
                    point = measure["point"]
                    gains = measure["pixel_ap"]-methods["baseline"]["pixel_ap"]
                    values = [100*measure[k] for k in ("pixel_ap","pixel_f1","pixel_aupro")]
                    writer.writerow([product,phase,group["count"],name,*values,gains*100,
                                     point["fp"],point["normal_fp"],point["missed_images"],point["threshold"]])
                    if phase=="full":
                        print(product,name,[round(v,4) for v in values],round(gains*100,3),
                              point["fp"],point["normal_fp"],point["missed_images"])
    with (OUT/"defects.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer = csv.writer(f,lineterminator="\n")
        writer.writerow(["category","defect","images","method","mean_single_image_ap_pct","wins","losses"])
        for name,record in full.items():
            all_rows = [(a["defect"],{**a["ap"],**b["ap"]}) for a,b in
                        zip(record["records"],local[name]["records"],strict=True) if a["area"]]
            for defect in sorted(set(k for k,_ in all_rows)):
                rows = [r for d,r in all_rows if d==defect]
                for method in rows[0]:
                    wins = sum(r[method]>r["baseline"] for r in rows)
                    losses = sum(r[method]<r["baseline"] for r in rows)
                    writer.writerow([name,defect,len(rows),method,100*sum(r[method] for r in rows)/len(rows),wins,losses])
    meta = dict(source=read(HERE/"manifest.json")["config"], runs={
        f: sha256((HERE/f).read_bytes()).hexdigest() for f in ("pilot.json","full.json","match8plus.json","control.json")},
        local_code=read(HERE/"match8plus.json")["code"],
        control_code=code_hash("match8_control.py"),
        estimated_dev30_if_other_routes_unchanged=estimate(local),
        errors={name:v["errors"] for name,v in full.items()},
        activation={name:v["rate"] for name,v in full.items()})
    (OUT/"audit.json").write_text(json.dumps(meta,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    build()
