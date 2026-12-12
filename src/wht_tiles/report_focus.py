"""Validate the paired 448-image replay and publish compact, reproducible results."""
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import tarfile

ROOT=Path(__file__).resolve().parents[2]
RUN=ROOT/"runs/stage6/wht_focus60_v2"
OUT=ROOT/"reports/wht-focus-60"
OLD=ROOT/"reports/wht-stable-60"
TITLES={"led":"LED","infusion_bottle_bottom5":"输液瓶底","work_piece14":"工件 14","nameplate7":"铭牌"}
METRICS={"pixel_ap":"像素 AP","pixel_f1":"像素 F1","pixel_aupro":"像素 AUPRO",
         "image_ap":"整图 AP","image_f1":"整图 F1","weighted":"五项加权"}


def digest(b):
    return sha256(b).hexdigest()


def audit():
    ref=json.loads((OLD/"gate.json").read_bytes())
    split_file=ROOT.parent/"项目记录/第二阶段/验证划分.json"
    split=json.loads(split_file.read_bytes())
    with tarfile.open(RUN/"focus.tar.gz") as archive:
        def blob(k):
            return archive.extractfile(k+".json").read()
        def load(k):
            return json.loads(blob(k))
        s=load("summary")
        p=load("frozen")
        assert s["selection"]==digest(blob("frozen"))
        config=p["config"]
        assert s["config"]==config
        assert config["base"]==digest((OLD/"recipe.json").read_bytes().replace(b"\r\n",b"\n"))
        assert config["split"]==digest(split_file.read_bytes())
        assert config["templates"]==[digest(f.read_bytes()) for f in sorted(
            (ROOT.parent/"Omni-AD-30-release/nameplate7/train/good").glob("*.png"))]
        for file,sha in config["code"].items():
            assert digest(Path(__file__).with_name(file).read_bytes().replace(b"\r\n",b"\n"))==sha
        assert set(p["records"])==set(TITLES)
        d,h={},{}
        devpaths=[]
        paths=[]
        for c,sha in p["records"].items():
            key="development/"+c
            assert digest(blob(key))==sha
            r=d[c]=load(key)
            assert r["config"]==config and r["selection"] is None
            assert r["paths"]==[v["image"] for v in split["development"] if v["category"]==c]
            assert len(r["routes"])==len(r["paths"]) and set(r["routes"])=={c}
            devpaths.extend(r["paths"])
            audit=r["decision"]["audit"]
            allowed=[k for k,v in audit.items() if v["allowed"]]
            selection=max(allowed,key=lambda k:audit[k]["value"]) if allowed else "keep"
            assert selection==r["decision"]["method"]==p["recipe"][c][1]
        assert set(p["recipe"])==set(ref["recipe"])==set(s["per_class"])
        for c,(old,k) in p["recipe"].items():
            assert old==ref["recipe"][c]
            r=h[c]=load("holdout/"+c)
            assert r["config"]==config and r["selection"]==s["selection"]
            assert archive.getmember("holdout/"+c+".json").mtime>=archive.getmember("frozen.json").mtime
            assert r["paths"]==[v["image"] for v in split["holdout"] if v["category"]==c]
            assert len(r["groups"])==len(r["paths"])==len(r["methods"])==len(r["scores"])
            assert set(r["groups"])=={c} and set(r["methods"])=={k}
            assert r["metrics"]==s["per_class"][c]
            assert all(abs(v-r["metrics"]["previous"][m])<1e-6 for m,v in ref["per_class"][c].items())
            if c not in TITLES:
                assert k=="keep"
            if k=="keep":
                assert r["metrics"]["focus"]==r["metrics"]["previous"]
            paths.extend(r["paths"])
        assert len(set(paths))==len(paths)==448 and len(set(devpaths))==len(devpaths)==167
        assert len(h)==29 and not set(paths).intersection(devpaths)
        assert s["route_matches"]==448 and s["replay_error"]<1e-6 and s["max_score_error"]<1e-6
        for mode,values in s["macro"].items():
            for metric,v in values.items():
                if metric=="weighted":
                    value=(13*(values["pixel_ap"]+values["pixel_f1"])+6*values["pixel_aupro"]
                           +9*(values["image_ap"]+values["image_f1"]))/50
                else:
                    value=mean(row["metrics"][mode][metric] for row in h.values())
                assert abs(value-v)<1e-12
        OUT.mkdir(exist_ok=True,parents=True)
        for name in ("frozen","summary"):
            (OUT/(name+".json")).write_bytes(blob(name))
        (OUT/"development.json").write_text(json.dumps({c:{k:r[k] for k in ("decision","metrics")}
            for c,r in d.items()},ensure_ascii=False,indent=2),encoding="utf8")
        return s,p,d,h

def report(s,p,d,h):
    def pair(c,key="pixel_ap"):
        prev,new=[100*h[c]["metrics"][v][key] for v in ("previous","focus")]
        return prev,new,new-prev
    with (OUT/"per_category.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f)
        w.writerow(["category","count","base","refinement"]+
                   [k+"_"+v for k in METRICS if k!="weighted" for v in ("old_pct","new_pct","diff_pp")])
        for c in sorted(h,key=lambda c:-pair(c)[2]):
            w.writerow([c,len(h[c]["paths"]),*p["recipe"][c]]+
                       [v for k in METRICS if k!="weighted" for v in pair(c,k)])
    a,b=[s["macro"][m]["pixel_ap"]*100 for m in ("previous","focus")]
    lines=[]
    add=lines.append
    add("# 四类缺陷定位实验\n")
    gap=f"距 60% 还差 {60-b:.3f} 个百分点" if b<60 else f"超过 60% 目标 {b-60:.3f} 个百分点"
    add(f"在服务器从头复跑 29 类、448 张保留图，像素 AP 从 {a:.3f}% 变为 **{b:.3f}%**，"
        f"变化 {b-a:+.3f} 个百分点，{gap}。29 类等权，webbing 无保留图。该划分在前几轮用过，不能作为独立盲测或官方成绩。\n")
    add("| 指标 | 上轮一致率回退 | 本轮 | 变化（百分点） |")
    add("|---|---:|---:|---:|")
    for k,label in METRICS.items():
        x,y=[s["macro"][m][k]*100 for m in ("previous","focus")]
        add(f"| {label} | {x:.3f}% | {y:.3f}% | {y-x:+.3f} |")
    add("\n## 四类保留集对照\n")
    add("| 类别 | 图数 | 新增处理 | 原像素 AP | 新像素 AP | 变化（百分点） | 对总均值贡献（百分点） |")
    add("|---|---:|---|---:|---:|---:|---:|")
    for c,label in TITLES.items():
        x,y,g=pair(c)
        add(f"| {label} | {len(h[c]['paths'])} | {p['recipe'][c][1]} | {x:.2f}% | {y:.2f}% | {g:+.2f} | {g/29:+.3f} |")
    add(f"\n其余 25 类逐类复核，五项指标均保持不变。硅片的像素 AP 为 {pair('silicon_piece1')[1]:.2f}%。"
        "同时沿用整图分数。五项加权按像素 AP、像素 F1、AUPRO、整图 AP 和整图 F1 各取 13、13、6、9、9，再除以 50。\n")
    add("## 开发集选型\n")
    add("| 类别 | 图数 | 旧 AP | 所选 AP | 留一折获胜次数 | 最差子集变化（百分点） |")
    add("|---|---:|---:|---:|---:|---:|")
    for c,label in TITLES.items():
        row=d[c]
        name=row["decision"]["method"]
        q=row["decision"]["audit"].get(name)
        x,y=[row["metrics"][n]["all"]["ap"]*100 for n in ("keep",name)]
        wins=str(q["wins"])+"/5" if q else "保留原方案"
        gain=q["worst"]*100 if q else 0
        add(f"| {label} | {len(row['paths'])} | {x:.2f}% | {y:.2f}% | {wins} | {gain:+.2f} |")
    add("\n- LED 先拟合内外亮带的位置，再将圆环展开，检测局部形变或亮度偏离。")
    add("- 输液瓶底保留外圈，比较相反方向灰度差和局部中值，降低反光对暗色异物的干扰。")
    add("- 工件 14 计算多个尺度的亮斑、颜色和沿圆周切线方向的差异。")
    add("- 铭牌使用 6 张正常训练图，在原分辨率上对齐后检测线条或笔画缺失。序列号和条码在不同模板间可能变化。")
    add("- keep 沿用旧配方。only 单用细节，mild 和 soft 对旧热图做乘法加权，joint 采用几何均值，strong 提高细节权重。")
    add("- 167 张开发图和 448 张保留图路径互斥。开发阶段用 16,384 档直方图估算 AP 和 F1。"
        "至少提升 1.5 个百分点 AP，F1 最多下降 1 个百分点，任一压力子集 AP 最多下降 2.5 个百分点。"
        "分层留一折的 5 次检验中，至少 4 次胜过原配方，至少 3 次距该折最好 AP 不超过 2.5 个百分点。"
        "通过者按 AP 增益、分折增益中位数、最差子集增益及 F1 增益加权排序，权重为 35%、35%、20%、10%。")
    add("- 先冻结再评测。对每张输入仅用正常特征库检索决定处理方式。保留集沿用原浮点评测、官方缩放和 200 阈值 AUPRO。"
        "未对保留集逐类择优，任何退步都计入均值。\n")
    add("## 复核记录\n")
    add(f"检索匹配 {s['route_matches']}/448，旧版逐类指标最大误差 {s['replay_error']:.4g}，逐图整图分数最大误差 {s['max_score_error']:.4g}。"
        f"峰值分配显存 {s['peak_mib']:.0f} MiB。冻结文件 SHA-256 为 `{s['selection']}`。\n")
    add("运行目录为 `runs/stage6/wht_focus60_v2`，依赖原有两份正常特征库和同级 `wht_stable60_v1` 记录。"
        "运行 `../../../.venv/bin/python run_focus.py` 前需要将三个实验模块及 ready 文件放入目录。"
        "推理时将 frozen.json 的 recipe 字段和 normal_prints 载入的正常模板传入 focus_maps.predict。\n")
    add("[上轮报告](../wht-stable-60/README.md) · [分项表](per_category.csv) · [冻结方案](frozen.json) · [开发指标](development.json) · [保留指标](summary.json)")
    (OUT/"README.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    print("\n".join(lines[:23]))


if __name__=="__main__":
    report(*audit())
