"""Audit the complete per-image experiment archive, then write a paired report."""
import csv
import hashlib
import json
import math
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from statistics import mean
import tarfile

from sklearn.metrics import precision_recall_curve,average_precision_score
import numpy as np

from run_tiles import choose
from tile_bank import digest, read, write, MODEL_HASH, SPLIT_HASH

METRICS = dict(pixel_ap="像素 AP", pixel_f1="像素 F1",pixel_aupro="像素 AUPRO",
               image_ap="整图 AP", image_f1="整图 F1",weighted="五项加权")
NAMES = dict(baseline="wCoat 原版",tiles="仅局部裁图",fusion="全类别固定融合",
             detail="融合加局部对比",dark="融合加暗线增强",selected="开发集选定方案")
WEIGHTS = dict(pixel_ap=13,pixel_f1=13,pixel_aupro=6,image_ap=9,image_f1=9)


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    parser.add_argument("--out",type=Path,default=Path("reports/wht-tiles-55"))
    args=parser.parse_args()
    split_path=Path("../项目记录/第二阶段/验证划分.json")
    split=read(split_path)
    prev=read(Path("reports/wht-vit-448/summary.json"))
    assert prev["model_sha256"]==MODEL_HASH
    original_dev=read(Path("reports/dino-dense/dense.json"))["categories"]
    dev=[p for r in original_dev.values() for p in r["dev"]]
    truth={r["image"]:r["label"] for part in ("development","holdout") for r in split[part]}
    assert len(truth)==2208
    rows={}
    with tarfile.open(args.archive) as a:
        def buf(p):
            return a.extractfile(p).read()
        def get(p):
            return json.loads(buf(p))
        summary=get("trial/summary.json")
        frozen=get("trial/selection.json")
        assert summary["config"]==frozen["config"]
        assert summary["config"]["split"]==SPLIT_HASH==digest(split_path)
        assert hashlib.sha256(buf("trial/selection.json")).hexdigest()==summary["selection_sha256"]
        assert frozen["recipe"]==summary["selected_recipe"]
        assert frozen["macro"]==summary["development"]["macro"]
        assert summary["config"]["build"]["parent"]==MODEL_HASH
        for f,expected in summary["config"]["code"].items():
            assert digest(Path(__file__).with_name(f))==expected
        assert get("dev536.json")==dev
        assert set(dev).issubset(r["image"] for r in split["development"])
        assert len(set(dev))==len(dev)==536
        for part,expected in (("development",dev),("holdout",[r["image"] for r in split["holdout"]])):
            summary_part=summary[part]
            results=summary_part["per_class"]
            assert results.keys()==prev["per_category"].keys() and len(results)==29
            paths=[]
            for cat,methods in results.items():
                r=get(f"trial/{part}/{cat}.json")
                assert r["metrics"]==methods and r["config"]==summary["config"]
                assert r["n"]==len(r["scores"])==len(r["paths"])==len(r["retrieved"])
                assert all(p.split("/")[0]==cat for p in r["paths"])
                paths.extend(r["paths"])
                labels=[truth[p] for p in r["paths"]]
                p,rec,_=precision_recall_curve(labels,r["scores"])
                image_f1=float(np.max(2*p*rec/(p+rec+1e-7)))
                image_ap=average_precision_score(labels,r["scores"])
                if part=="development":
                    assert choose(methods)==frozen["recipe"][cat] and r["recipe"] is None
                else:
                    assert r["recipe"]==summary["selection_sha256"]
                    rows[cat]=dict(n=r["n"],anomalies=sum(labels),
                                   routed=Counter(frozen["recipe"].get(g,"baseline") for g in r["retrieved"]))
                for name,v in methods.items():
                    assert abs(v["image_f1"]-image_f1)<1e-10 and abs(v["image_ap"]-image_ap)<1e-10
                    assert all(math.isfinite(x) and 0<=x<=1 for x in v.values())
            assert sorted(paths)==sorted(expected) and summary_part["images"]==len(paths)
            for method,macro in summary_part["macro"].items():
                for key in WEIGHTS:
                    assert abs(mean(row[method][key] for row in results.values())-macro[key])<1e-10
                assert abs(sum(v*macro[k] for k,v in WEIGHTS.items())/50-macro["weighted"])<1e-10
    results=summary["holdout"]["per_class"]
    macro=summary["holdout"]["macro"]
    base,ctrl,sel=[macro[k] for k in ("baseline","fusion","selected")]
    def diff(c,k="pixel_ap"):
        return results[c]["selected"][k]-results[c]["baseline"][k]
    order=sorted(results,key=diff,reverse=True)
    large=[c for c in results if rows[c]["n"]>=10]
    delta=sel["pixel_ap"]-base["pixel_ap"]
    gap=sel["pixel_ap"]-.55
    count=Counter(frozen["recipe"].values())
    routed=sum((r["routed"] for r in rows.values()),Counter())
    lines=["# wCoat 加高分辨率局部裁图 · 服务器对照","",
           f"固定的 29 类、448 张保留图上，开发集选定方案的像素 AP 为 **{sel['pixel_ap']:.2%}**，"
           f"相对同批原版变化 {delta*100:+.2f} 个百分点。"
           +(f"超过 55% 目标 {gap*100:.2f} 个百分点。" if gap>=0 else f"距 55% 还差 {-gap*100:.2f} 个百分点。"),"",
           "## 保留集结果","",
           "| 指标 | 原版 | 固定融合 | 开发集选定 | 选定减原版（百分点） |","| --- | ---: | ---: | ---: | ---: |"]
    for k,title in METRICS.items():
        lines.append(f"| {title} | {base[k]:.2%} | {ctrl[k]:.2%} | {sel[k]:.2%} | {(sel[k]-base[k])*100:+.2f} |")
    lines += ["", f"像素 AP 上升 {sum(diff(c)>1e-9 for c in results)} 类，下降 {sum(diff(c)<-1e-9 for c in results)} 类，"
              f"持平 {sum(abs(diff(c))<=1e-9 for c in results)} 类。保留图至少 10 张的 {len(large)} 类，"
              f"平均变化 {100*mean(diff(c) for c in large):+.2f} 个百分点。"
              "五项加权使用像素 AP 和 F1 各 13、整图 AP 和 F1 各 9、AUPRO 6，按权重和 50 归一化。","",
              f"对照 [原版 448 张记录](../wht-vit-448/README.md)，逐图整图分数最大绝对差 {summary['max_abs_score_delta']:.3g}，"
              f"逐类五项指标最大绝对差 {summary['max_abs_metric_delta']:.3g}。全部热图方案沿用同一整图分数。","",
              "## 开发集选型","",
              "每种方法都在固定的 536 张开发图上单独计算，不把开发得分与保留得分直接比较。","",
              "| 方案 | 像素 AP | 像素 F1 | AUPRO | 被选中的产品组数 |","| --- | ---: | ---: | ---: | ---: |"]
    for m,v in summary["development"]["macro"].items():
        lines.append(f"| {NAMES[m]} | {v['pixel_ap']:.2%} | {v['pixel_f1']:.2%} | {v['pixel_aupro']:.2%} | {count[m]} |")
    lines += ["", "选型时以 0.65 × 像素 AP + 0.25 × 像素 F1 + 0.10 × AUPRO 选最高项。"
              "相对原版，像素 AP 至少提高 1 个百分点且该加权值至少提高 0.5 个百分点才采用。"
              "保留集开始前一次性写出配方，每类只按开发分数作选择。","",
              "推理依据当前图像选出的前 6 张正常参照图投票，同一训练组超过半数才使用该组配方，其余回退原版。"
              f"保留集 {summary['holdout']['retrieved_same_group']}/448 张的检索组与评测产品一致。"
              "实际执行次数为 "+"，".join(f"{NAMES[m]} {v}" for m,v in routed.items())+"。","",
              "## 实验实现","",
              "- 复用 wht_vit e4f4cea 的 multiscale 模型和 664 张正常参照图。按原模型保存的 RGB 模板校验值，在 2,252 张正常训练图中还原参照顺序。"
              "每张图取四角各 60% 宽高，重叠区域线性加权，按宽高比调整网格，每块约 42 × 42 个 patch。","",
              "- 裁图分支提取冻结 DINOv2 ViT-S/14 第 6、12 层特征。仅用正常局部特征计算 256 维非中心化 PCA。"
              "复用 wCoat 的前 12 张检索结果，限定相同角落，使用余弦距离与 0.35 倍归一化坐标平方距离，平衡最近邻与前三邻居均值。","",
              "- 固定融合取原热图与裁图热图的几何平均。两种增强分别按局部背景对比和暗线响应加权。测试时不从文件名、标签或掩码选库。"
              "各类按官方长边 512 约定独立评分再等权平均。织带没有保留图，沿用原版作回退。","",
              "训练数据沿用按产品分目录的正常图，后续仍需适配比赛现场训练输入。保留集已用于既往实验对比。此次为精度研究，"
              "同时运行多个对照，未验收比赛时延、镜像和正式分数。","",
              "## 逐类保留集像素 AP","",
              "选项一列给出该训练组的固定配方。实际推理按检索结果投票，逐图执行情况见 CSV。","",
              "| 类别 | 图数 | 选项 | 原版 | 固定融合 | 选定 | 变化（百分点） |",
              "| --- | ---: | --- | ---: | ---: | ---: | ---: |"]
    for c in order:
        v=results[c]
        lines.append(f"| {c} | {rows[c]['n']} | {frozen['recipe'][c]} | {v['baseline']['pixel_ap']:.2%} | "
                     f"{v['fusion']['pixel_ap']:.2%} | {v['selected']['pixel_ap']:.2%} | {100*diff(c):+.2f} |")
    lines+=["","[逐类五项指标](per_category.csv) · [冻结配方](selection.json) · [汇总与校验记录](summary.json)",""]
    args.out.mkdir(parents=True,exist_ok=True)
    write(args.out/"summary.json",summary)
    write(args.out/"selection.json",frozen)
    with (args.out/"per_category.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f)
        w.writerow(["类别","图数","缺陷图","配置","实际调用次数"]+[f"{m}_{k}" for m in macro for k in WEIGHTS]+["pixel_ap_delta_pp"])
        for c in order:
            w.writerow([c,rows[c]["n"],rows[c]["anomalies"],frozen["recipe"][c],
                        json.dumps(rows[c]["routed"]),*[results[c][m][k] for m in macro for k in WEIGHTS],100*diff(c)])
    (args.out/"README.md").write_text("\n".join(lines),encoding="utf-8")
    print("\n".join(lines[:30]))
    print([(c,round(diff(c)*100,3)) for c in order[:6]+order[-5:]])


if __name__=="__main__":
    main()
