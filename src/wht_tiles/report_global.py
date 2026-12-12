"""Audit the global correction against the original surface recipe and the full split."""
from pathlib import Path
import csv
import json
import tarfile
from hashlib import sha256
from statistics import mean, median

from global_choice import BASE,CANDIDATES,select

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"reports/wht-global-30"
PARENT=ROOT/"reports/wht-surface-60"
RUN=ROOT/"runs/stage6/wht_global30_v4"
LABELS={"previous":"60.75% 版本","guided":"边缘引导","context":"局部背景对比",
        "reference":"正常模板纹理","scales":"跨尺度一致性","combined":"四项组合"}
METRICS={"pixel_ap":"像素 AP","pixel_f1":"像素 F1","pixel_aupro":"像素 AUPRO",
         "image_ap":"整图 AP","image_f1":"整图 F1","weighted":"五项加权"}


def digest(data):
    return sha256(data).hexdigest()


def audit():
    path=ROOT.parent/"项目记录/第二阶段/验证划分.json"
    split=json.loads(path.read_bytes())
    original=json.loads((PARENT/"summary.json").read_bytes())
    with tarfile.open(RUN/"global.tar.gz") as f,tarfile.open(
            RUN.parent/"wht_focus60_v2/focus.tar.gz") as old:
        def blob(k):
            return f.extractfile(k+".json").read()
        s=json.loads(blob("summary"))
        p=json.loads(blob("frozen"))
        assert s["selection"]==digest(blob("frozen"))
        cfg=s["config"]
        assert cfg==p["config"] and cfg["split"]==digest(path.read_bytes())
        assert cfg["base"]==digest((PARENT/"frozen.json").read_bytes())
        assert cfg["base_summary"]==digest((PARENT/"summary.json").read_bytes())
        assert p["recipe"]==json.loads((PARENT/"frozen.json").read_bytes())["recipe"]
        assert cfg["labels"]==[digest(q.read_bytes()) for q in sorted(
            (ROOT.parent/"Omni-AD-30-release/nameplate7/train/good").glob("*.png"))]
        for k,h in cfg["code"].items():
            assert h==digest(Path(__file__).with_name(k).read_bytes().replace(b"\r\n",b"\n"))
        dev={}
        paths={}
        counts={}
        errs=[]
        score_errors=[]
        for name,nclasses,total in [("development",30,1760),("holdout",29,448)]:
            cohort=s[name]
            paths[name]=[]
            counts[name]={}
            expected={BASE,*CANDIDATES} if name=="development" else {BASE,p["challenger"]}
            assert set(cohort["macro"])==expected and len(cohort["per_class"])==nclasses
            matches=0
            for c,results in cohort["per_class"].items():
                key=name+"/"+c
                r=json.loads(blob(key))
                assert cfg==r["config"] and r["metrics"]==results and set(results)==expected
                rows=[q for q in split[name] if q["category"]==c]
                assert r["paths"]==[q["image"] for q in rows]
                assert len(r["routes"])==len(r["scores"])==len(rows)
                assert all(v["image_ap"]==results[BASE]["image_ap"] and v["image_f1"]==results[BASE]["image_f1"]
                           for v in results.values())
                counts[name][c]=(len(rows),sum(q["label"] for q in rows))
                paths[name].extend(r["paths"])
                matches+=sum(g==c for g in r["routes"])
                if name=="development":
                    assert r["selection"] is None and p["records"][c]==digest(blob(key))
                    dev[c]=r
                else:
                    assert s["selection"]==r["selection"]
                    assert f.getmember(key+".json").mtime>=f.getmember("frozen.json").mtime
                    ref=json.loads(old.extractfile(key+".json").read())
                    assert r["routes"]==ref["groups"] and r["paths"]==ref["paths"]
                    errs.extend(abs(v-results[BASE][k]) for k,v in original["per_class"][c]["surface"].items())
                    score_errors.extend(abs(a-b) for a,b in zip(r["scores"],ref["scores"],strict=True))
            assert len(set(paths[name]))==len(paths[name])==total==cohort["samples"]
            assert matches==cohort["matches"]
            for k,m in cohort["macro"].items():
                for key,v in m.items():
                    calc=(13*(m["pixel_ap"]+m["pixel_f1"])+9*(m["image_ap"]+m["image_f1"])+6*m["pixel_aupro"])/50 if key=="weighted" else mean(
                        row[k][key] for row in cohort["per_class"].values())
                    assert abs(v-calc)<1e-10
        assert not set(paths["development"]).intersection(paths["holdout"])
        assert set(dev)-set(s["holdout"]["per_class"])=={"webbing"}
        assert max(errs)==s["max_metric_error"]<1e-6 and max(score_errors)==s["max_score_error"]<1e-6
        decision=select(dev)
        assert decision["challenger"]==p["challenger"] and decision["selected"]==p["selected"]
        for method,row in decision["audit"].items():
            for k,v in row.items():
                assert abs(v-p["audit"][method][k])<1e-10
        OUT.mkdir(parents=True,exist_ok=True)
        for k in ("summary","frozen"):
            (OUT/(k+".json")).write_bytes(blob(k))
        return s,p,counts


def report(s,p,counts):
    candidate=p["challenger"]
    chosen=p["selected"]
    label=LABELS[candidate]
    def delta(r,k=candidate,m="pixel_ap"):
        return 100*(r[k][m]-r[BASE][m])
    def wins(rows,k=candidate):
        a=[delta(r,k) for r in rows.values()]
        up=sum(v>.0001 for v in a)
        down=sum(v<-.0001 for v in a)
        return up,down,len(a)-up-down
    def path_score(name,c,k):
        return 100*s[name]["per_class"][c][k]["pixel_ap"]
    for name in ("development","holdout"):
        with (OUT/(name+".csv")).open("w",encoding="utf-8-sig",newline="") as f:
            w=csv.writer(f)
            w.writerow(["category","n","defects","method","pixel_ap_pct","pixel_f1_pct","pixel_aupro_pct",
                        "image_ap_pct","image_f1_pct","pixel_ap_gain_pp","pixel_f1_gain_pp"])
            for c,results in sorted(s[name]["per_class"].items(),key=lambda i:-delta(i[1])):
                for k,r in results.items():
                    w.writerow([c,*counts[name][c],k,*[r[z]*100 for z in METRICS if z!="weighted"],
                                delta(results,k),delta(results,k,"pixel_f1")])
    dev=s["development"]
    test=s["holdout"]
    lines=["# 30 类通用定位改进实验",""]
    add=lines.append
    if chosen==BASE:
        add(f"没有方法通过开发集预设门槛，保留原版本。下方的{label}是探索性对照。")
    else:
        add(f"开发集按统一规则选出**{label}**。新处理对所有输入使用同一组参数，保留上一轮已有的检索和分类别处理。")
    add("\n| 数据 | 评测范围 | 原版像素 AP | 对照像素 AP | 变化（百分点） | 提升 / 下降 / 持平 |")
    add("|---|---|---:|---:|---:|---:|")
    for title,cohort in [("开发集",dev),("保留集",test)]:
        r=cohort["macro"]
        cnt=" / ".join(map(str,wins(cohort["per_class"])))
        add(f"| {title} | {len(cohort['per_class'])} 类，{cohort['samples']} 张 | {100*r[BASE]['pixel_ap']:.3f}% | "
            f"{100*r[candidate]['pixel_ap']:.3f}% | {delta(r):+.3f} | {cnt} |")
    add("\n按类别等权平均。开发集用于选型，保留集用于复核，两个集合的 AP 不能直接相减。保留图在此前几轮已经使用过，不能代表新的盲测或官方成绩。\n")
    add("## 开发集五组对照\n")
    add("| 方案 | 像素 AP | F1 | AUPRO | AP 变化（百分点） | 剔除 webbing 的变化 | 提升类别数 | 通过门槛 |")
    add("|---|---:|---:|---:|---:|---:|---:|---|")
    for k in (BASE,*CANDIDATES):
        m=dev["macro"][k]
        row=p["audit"].get(k)
        detail=f"{row['without_webbing']*100:+.3f} | {row['wins']} | "+("是" if row["eligible"] else "否") if row else "— | — | —"
        add(f"| {LABELS[k]} | {m['pixel_ap']*100:.3f}% | {m['pixel_f1']*100:.3f}% | {m['pixel_aupro']*100:.3f}% | "
            f"{delta(dev['macro'],k):+.3f} | {detail} |")
    add("\n- 边缘引导利用两个邻域中颜色与异常分数的相关性调整轮廓。局部背景对比根据两个尺度的邻域均值降低广泛高响应。")
    add("- 正常模板纹理比较输入和检索到的六张正常图的局部纹理能量。跨尺度一致性利用粗尺度与四块重叠裁图的共同响应。组合方案固定加权融合四项。所有方案沿用相同的整图输出。")
    add("- 预设接受条件为平均像素 AP 至少提高 0.10 个百分点，剔除 webbing 后至少提高 0.05 个百分点，至少 16 类有提升，中位增益为正，像素 F1 和 AUPRO 分别最多下降 0.20 和 0.30 个百分点。合格项按平均增益、截尾均值、中位数、F1 和 AUPRO 增益排序。")
    add("- webbing 有 19 张正常参考图，开发集仅 1 张正常图和 2 张缺陷图，无保留图。原版本对该类用全图默认分支。\n")
    add("## 五项指标与分组复核\n")
    add("| 指标 | 开发原版 | 开发对照 | 保留原版 | 保留对照 | 保留变化（百分点） |")
    add("|---|---:|---:|---:|---:|---:|")
    for k,t in METRICS.items():
        vals=[cohort["macro"][v][k]*100 for cohort in (dev,test) for v in (BASE,candidate)]
        add(f"| {t} | "+" | ".join(f"{v:.3f}%" for v in vals)+f" | {vals[3]-vals[2]:+.3f} |")
    add("\n| 分组 | 类别数 | 平均 AP 变化（百分点） | 中位数 |")
    add("|---|---:|---:|---:|")
    for t,cohort,subset in [
            ("开发集不含 webbing",dev,[c for c in dev["per_class"] if c!="webbing"]),
            ("保留图少于 10 张",test,[c for c,v in counts["holdout"].items() if v[0]<10]),
            ("保留图至少 10 张",test,[c for c,v in counts["holdout"].items() if v[0]>=10]),
            ("保留集剔除前一轮新增的四个专项类别",test,[c for c,r in p["recipe"].items() if r[1:]==["keep","keep"]])]:
        gains=[delta(cohort["per_class"][c]) for c in subset]
        add(f"| {t} | {len(gains)} | {mean(gains):+.3f} | {median(gains):+.3f} |")
    add("\n## 逐类像素 AP\n")
    add("| 产品 | 开发图数 | 开发原版 | 开发对照 | 开发变化 | 保留图数 | 保留原版 | 保留对照 | 保留变化 |")
    add("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for c in sorted(dev["per_class"],key=lambda c:-delta(dev["per_class"][c])):
        line=f"| {c} |"
        for name in ("development","holdout"):
            if c not in counts[name]:
                line+=" — | — | — | — |"
                continue
            a,b=[path_score(name,c,k) for k in (BASE,candidate)]
            line+=f" {counts[name][c][0]} | {a:.2f}% | {b:.2f}% | {b-a:+.2f} |"
        add(line)
    add("\n## 复核记录\n")
    add(f"开发集检索匹配 {dev['matches']}/1760，保留集匹配 {test['matches']}/448。两组路径无交集。"
        f"原配方与上轮保留集的最大逐类指标误差为 {s['max_metric_error']:.3g}，最大整图分数误差为 {s['max_score_error']:.3g}。"
        f"本轮峰值分配显存 {s['peak_mib']:.0f} MiB。共享环境的多方案对照耗时不用于认定比赛时限。\n")
    add(f"冻结记录 SHA-256 为 `{s['selection']}`。服务器目录为 `runs/stage6/wht_global30_v4`，依赖上轮的四个实验目录及特征库。"
        "在该目录放入四个实验模块和 ready 文件后运行 `../../../.venv/bin/python run_global.py`。本地归档后用 `python src/wht_tiles/report_global.py` 核验。"
        "调用 `global_maps.predict` 时传入冻结记录、原 TiledMatcher 和铭牌正常模板。\n")
    add("[上轮六类实验](../wht-surface-60/README.md) · [冻结选择](frozen.json) · [开发集全表](development.csv) · [保留集全表](holdout.csv) · [完整指标](summary.json)")
    (OUT/"README.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    print("\n".join(lines[:18]))
    print("\n".join(lines[24:38]))


if __name__=="__main__":
    report(*audit())
