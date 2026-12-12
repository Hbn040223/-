"""Validate supplementary rerun against the full focus replay before reporting 29 classes."""
from pathlib import Path
import csv
import json
from statistics import mean
import tarfile
from report_focus import ROOT,METRICS,digest,TITLES
from robust_choice import expand

OUT=ROOT/"reports/wht-surface-60"
RUN=ROOT/"runs/stage6/wht_surface60_v3"
PARENT=ROOT/"reports/wht-focus-60"
EXTRA={"capacitor1":"电容 1","wafer2":"晶圆 2"}


def build():
    parent=json.loads((PARENT/"summary.json").read_bytes())
    pplan=json.loads((PARENT/"frozen.json").read_bytes())
    split_file=ROOT.parent/"项目记录/第二阶段/验证划分.json"
    split=json.loads(split_file.read_bytes())
    first=set(json.loads((RUN.parent/"wht_tiles_55_v1/dev536.json").read_bytes()))
    with tarfile.open(RUN/"surface.tar.gz") as ar,tarfile.open(RUN.parent/"wht_focus60_v2/focus.tar.gz") as old:
        def blob(name):
            return ar.extractfile(name+".json").read()
        s=json.loads(blob("summary"))
        p=json.loads(blob("frozen"))
        assert digest(blob("frozen"))==s["selection"]
        conf=s["config"]
        assert p["config"]==conf and set(p["records"])==set(EXTRA)
        assert conf["parent"]==digest((PARENT/"frozen.json").read_bytes())==parent["selection"]
        assert conf["base"]==digest((PARENT/"summary.json").read_bytes())
        assert conf["split"]==digest(split_file.read_bytes())
        for name,sha in conf["code"].items():
            assert digest(Path(__file__).with_name(name).read_bytes().replace(b"\r\n",b"\n"))==sha
        d={}
        assert len(p["recipe"])==29 and set(p["recipe"])==set(pplan["recipe"])==set(s["per_class"])
        dev,test=[],[]
        for c,(route,branch,method) in p["recipe"].items():
            assert [route,branch]==pplan["recipe"][c]
            assert s["per_class"][c]["focus"]==parent["per_class"][c]["focus"]
            if method=="keep":
                assert s["per_class"][c]["surface"]==s["per_class"][c]["focus"]
            if c not in EXTRA:
                assert method=="keep"
                continue
            key="development/"+c
            assert p["records"][c]==digest(blob(key))
            item=d[c]=json.loads(blob(key))
            assert item["config"]==conf and item["selection"] is None
            rows=[r for r in split["development"] if r["category"]==c]
            selected=expand(rows,first|{r["image"] for r in rows if not r["label"]},88)
            assert item["paths"]==[r["image"] for r in selected]
            dev.extend(item["paths"])
            audit=item["decision"]["audit"]
            accepted=[k for k,v in audit.items() if v["allowed"]]
            best=max(accepted,key=lambda k:audit[k]["value"]) if accepted else "keep"
            assert method==item["decision"]["method"]==best
            name="holdout/"+c
            prev=json.loads(old.extractfile(name+".json").read())
            result=json.loads(blob(name))
            assert result["paths"]==prev["paths"] and result["routes"]==prev["groups"]
            assert ar.getmember(name+".json").mtime>=ar.getmember("frozen.json").mtime
            assert result["selection"]==s["selection"] and result["metrics"]==s["per_class"][c]
            assert result["scores"]==prev["scores"] and set(result["routes"])=={c}
            test.extend(result["paths"])
        assert len(set(dev))==175 and len(set(test))==72 and not set(dev).intersection(test)
        for mode in ("focus","surface"):
            m=s["macro"][mode]
            for k,v in m.items():
                if k=="weighted":
                    expected=(13*(m["pixel_ap"]+m["pixel_f1"])+9*(m["image_ap"]+m["image_f1"])+6*m["pixel_aupro"])/50
                else:
                    expected=mean(r[mode][k] for r in s["per_class"].values())
                assert abs(expected-v)<1e-12
        OUT.mkdir(parents=True,exist_ok=True)
        for name in ("frozen","summary"):
            (OUT/(name+".json")).write_bytes(blob(name))
        (OUT/"development.json").write_text(json.dumps({c:{k:v[k] for k in ("decision","metrics")}
                 for c,v in d.items()},ensure_ascii=False,indent=2),encoding="utf8")
    render(parent,p,s,d,split)


def render(parent,p,s,d,split):
    names={**TITLES,**EXTRA}
    counts={c:sum(r["category"]==c for r in split["holdout"]) for c in p["recipe"]}
    def values(c,k):
        a,b=parent["per_class"][c]["previous"][k],s["per_class"][c]["surface"][k]
        return a*100,b*100,(b-a)*100
    with (OUT/"per_category.csv").open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.writer(f)
        w.writerow(["category","holdout_n","base","focus","surface"]+
                   [k+"_"+t for k in METRICS if k!="weighted" for t in ("initial_pct","final_pct","delta_pp")])
        for c in sorted(p["recipe"],key=lambda c:-values(c,"pixel_ap")[2]):
            w.writerow([c,counts[c],*p["recipe"][c]]+[v for k in METRICS if k!="weighted" for v in values(c,k)])
    a,b,g=parent["macro"]["previous"],s["macro"]["focus"],s["macro"]["surface"]
    ap=g["pixel_ap"]*100
    gap=f"距 60% 还差 {60-ap:.3f} 个百分点" if ap<60 else f"超过 60% 目标 {ap-60:.3f} 个百分点"
    ls=["# 六类缺陷定位实验汇总","",
        f"29 类、448 张公开数据保留图，最终像素 AP **{ap:.3f}%**，较初始配方变化 {ap-100*a['pixel_ap']:+.3f} 个百分点，{gap}。"
        "这些图片在之前的实验里已经用过，结果不代表未见数据或比赛成绩。","",
        "| 指标 | 起点 | 四类实验 | 追加两类后 | 累计变化（百分点） |","|---|---:|---:|---:|---:|"]
    for k,label in METRICS.items():
        ls.append(f"| {label} | {100*a[k]:.3f}% | {100*b[k]:.3f}% | {100*g[k]:.3f}% | {100*(g[k]-a[k]):+.3f} |")
    ls+=["","## 六类保留图对照","","| 类别 | 图数 | 本轮新增处理 | 起点 AP | 最终 AP | 差值（百分点） |","|---|---:|---|---:|---:|---:|"]
    for c,t in names.items():
        x,y,z=values(c,"pixel_ap")
        k=p["recipe"][c][2 if c in EXTRA else 1]
        ls.append(f"| {t} | {counts[c]} | {k} | {x:.2f}% | {y:.2f}% | {z:+.2f} |")
    ls+=["","keep 表示稳定性门槛拦下了候选，沿用原方案。其余 23 类均未改动。","",
         "## 追加实验","","| 类别 | 开发图 | 原 AP | 新 AP | 选型 |","|---|---:|---:|---:|---|"]
    for c,t in EXTRA.items():
        k=d[c]["decision"]["method"]
        x,y=[100*d[c]["metrics"][i]["all"]["ap"] for i in ("keep",k)]
        ls.append(f"| {t} | {len(d[c]['paths'])} | {x:.2f}% | {y:.2f}% | {k} |")
    ls+=["","- 电容 1 通过表面颜色估计电极附近的横向区域，比较暗纹、亮点和阴影响应。晶圆 2 利用检索到的正常模板估计明暗变化范围，扣除大范围光照差异，再寻找异常斑点和纹理。",
         "- 电容使用全部 87 张开发图。晶圆保留前期样本和全部正常开发图，按固定哈希补到 88 张。与[四类实验](../wht-focus-60/README.md)使用相同的稳定性门槛，开发指标为直方图近似。",
         "- 先用四类配方在服务器完整复跑 448 张。看到四类结果后，追加两个此前未改动的类别，基于开发集冻结这两个分支，再逐张复跑对应的 72 张。其余 376 张沿用本轮四类实验记录。通过输入路径、检索分组、整图分数、逐类基线指标一致性检查。最终 29 类等权，不按保留集择优拼接。",
         "- 完整推理使用原 TiledMatcher、正常铭牌模板与 frozen.json 的 recipe 字段，调用 surface_maps.predict。补充实验只加载全图模型，原因是这两类均未启用裁图。","",
         "[逐类数据](per_category.csv) · [冻结方案](frozen.json) · [追加开发指标](development.json) · [保留指标](summary.json)"]
    (OUT/"README.md").write_text("\n".join(ls)+"\n",encoding="utf8")
    print("\n".join(ls[:32]))


if __name__=="__main__":
    build()
