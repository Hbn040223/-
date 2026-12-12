"""Audit the server run against both the independent replay and the local baseline."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("reports/dino-dense"))
    parser.add_argument("--split", type=Path, default=Path("../项目记录/第二阶段/验证划分.json"))
    args = parser.parse_args()
    base = read(Path("reports/dino-local-study/blend.json"))
    replay, run = [read(args.out / f) for f in ("reference.json","dense.json")]
    spec, rows = run["config"], run["categories"]
    assert spec["bundle"] == replay["config"]["bundle"]
    assert spec["split"] == replay["config"]["split"] == base["config"]["split_sha256"]
    assert sha256(args.split.read_bytes()).hexdigest() == spec["split"]
    split = read(args.split)
    assert rows.keys() == replay["categories"].keys() == base["categories"].keys()
    assert len(rows) == 29 and sum(r["images"] for r in rows.values()) == run["images"] == 448
    for name, expected in spec["source"].items():
        code = Path(__file__).with_name(name).read_bytes()
        assert expected in {sha256(code).hexdigest(), sha256(code.replace(b"\r\n",b"\n")).hexdigest()}, name
    diffs, check, counts, table = [], [], Counter(), []
    for cat, row in rows.items():
        held = [x for x in split["holdout"] if x["category"] == cat]
        dev = {x["image"] for x in split["development"] if x["category"] == cat}
        assert row["config"] == spec and row["images"] == len(held) == base["categories"][cat]["images"]
        assert len(set(row["dev"])) == len(row["dev"]) == min(spec["cap"], len(dev))
        assert set(row["dev"]) <= dev and not dev.intersection(x["image"] for x in held)
        old = row["holdout"]["reference"]
        ref = replay["categories"][cat]["metrics"]
        check.extend(abs(ref[k]-old[k]) for k in old)
        dev_ap = {k:v["pixel_ap"] for k,v in row["development"].items()}
        best = max(dev_ap, key=dev_ap.get)
        selected = best if dev_ap[best]-dev_ap["reference"] >= .01 else "reference"
        assert row["selected"] == selected
        counts[selected] += 1
        new = row["holdout"][selected]
        assert all(new[m] == old[m] for m in ("image_ap","image_f1"))
        delta = new["pixel_ap"] - old["pixel_ap"]
        diffs.append(delta)
        table.append((delta, f'| {cat} | {row["images"]} | {selected} | {dev_ap["reference"]:.2%} | '
                      f'{dev_ap[selected]:.2%} | {old["pixel_ap"]:.2%} | {new["pixel_ap"]:.2%} | {delta*100:+.2f} |'))
    macro = run["macro"]
    for method in ("reference","selected"):
        for k, score in macro[method].items():
            assert abs(score - mean(r["holdout"][r["selected"] if method=="selected" else method][k]
                                    for r in rows.values())) < 1e-10
    old, new = macro["reference"], macro["selected"]
    subset = [r for r in rows.values() if r["images"]>=10]
    sub_old = mean(r["holdout"]["reference"]["pixel_ap"] for r in subset)
    sub_new = mean(r["holdout"][r["selected"]]["pixel_ap"] for r in subset)
    dev_means = {k:mean(r["development"][k]["pixel_ap"] for r in rows.values())
                 for k in next(iter(rows.values()))["development"]}
    gap = new["pixel_ap"] - .45
    goal = f"超过 45% 目标 {gap*100:.2f} 个百分点" if gap>=0 else f"距 45% 还差 {-gap*100:.2f} 个百分点"
    lines = [
        "# 服务器 DINOv2 高分辨率定位实验", "",
        f'29 类 448 张保留图按类别等权平均，像素 AP 从 {old["pixel_ap"]:.2%} 变为 '
        f'**{new["pixel_ap"]:.2%}**（{mean(diffs)*100:+.2f} 个百分点），{goal}。'
        f'{sum(d>0 for d in diffs)} 类上升，{sum(d<0 for d in diffs)} 类下降，{diffs.count(0.)} 类持平。', "",
        "| 方法 | 像素 AP | 像素 F1 | 整图 AP | 整图 F1 |","| --- | ---: | ---: | ---: | ---: |",
        *["| "+label+" | "+" | ".join(f"{r[m]:.2%}" for m in ("pixel_ap","pixel_f1","image_ap","image_f1"))+" |"
          for label,r in (("服务器独立复测",replay["macro"]),("同批对照",old),("开发集选定",new))], "",
        f'本机基线为 {base["macro"]["mix_pair"]["pixel_ap"]:.4%}。服务器独立复测与同批对照逐类四项指标的最大差异为 '
        f'{100*max(check):.6f} 个百分点。整图分数仍由 ResNet-18 计算。', "",
        f'为检查少样本类别的影响，另看保留图至少有 10 张的 {len(subset)} 类，共 '
        f'{sum(r["images"] for r in subset)} 张。其像素 AP 从 {sub_old:.2%} 变为 {sub_new:.2%}，'
        f'变化 {(sub_new-sub_old)*100:+.2f} 个百分点。这项诊断未用于选型。', "",
        "## 方法与评测范围","",
        f'每类从 train/good 按固定哈希顺序最多取 {spec["normals"]} 张，长边 {spec["edge"]}，保留宽高比，'
        "使用 DINOv2 ViT-S/14 第 6、12 层全部局部特征。每个类别独立建库。"
        "仅用开发集选择方案，每类按正常与缺陷图片比例最多抽取 "
        f'{spec["cap"]} 张，共 {run["development"]} 张。候选必须比对照高至少 1 个百分点。'
        "每类先写入选型记录，再读取该类保留图进行推理。织带没有保留图。", "",
        "- reference 沿用原模型和 14 类双尺度平均。",
        "- dense 按余弦距离匹配最相似的正常块。",
        "- spatial 在余弦距离中加入 0.35 倍归一化位置距离的平方。",
        "- fused 取两张新热图的均值，乘以原热图的三次方。",
        "- detail 在 fused 上用局部背景对比度加权。", "",
        "各方案选中类别数为 "+"，".join(f"{k} {n}" for k,n in counts.items())+"。"
        "原尺寸热图按官方离线脚本缩放至长边 512，计算像素 AP 和最大 F1。"
        "保留集已重复使用，仅供实验对比。此次未验收比赛推理时延、镜像和线上成绩。", "",
        "## 开发子集固定方法对照","",
        "各类使用同一种方法时的开发子集宏平均。保留集仅验证对照与预先选定的方法。","",
        "| 固定方法 | 开发像素 AP |","| --- | ---: |",
        *[f"| {k} | {score:.2%} |" for k,score in dev_means.items()],"",
        "## 逐类结果","",
        "| 类别 | 保留图 | 方案 | 开发对照 AP | 开发选定 AP | 保留对照 AP | 保留选定 AP | 变化（百分点） |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |",
        *[line for _,line in sorted(table,reverse=True)], "",
        "[独立复测](reference.json) · [训练清单、开发选择与保留结果](dense.json) · [配方](recipe.json) · [复跑说明](reproduce.md)", ""]
    recipe = dict(edge=spec["edge"], bundle=spec["bundle"],
                  categories={cat:{k:r[k] for k in ("selected","train","patches")} for cat,r in rows.items()})
    (args.out / "recipe.json").write_text(json.dumps(recipe, indent=2)+"\n", encoding="utf-8")
    (args.out / "README.md").write_text("\n".join(lines),encoding="utf-8")
    print("\n".join(lines[:10]))


if __name__ == "__main__":
    main()
