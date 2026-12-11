"""Validate the paired comparison and generate the local experiment report."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import shutil
from statistics import mean


LABEL = {"previous": "沿用原方案", "full": "全图", "tiles": "裁图", "selected": "开发集选定"}
PIXEL = ("pixel_ap", "pixel_f1")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def render(selection, unified, controls):
    dev, hold = selection["categories"], unified["categories"]
    fixed = set(selection["fixed_pilot"])
    if (len(dev) != 25 or len(hold) != 29 or len(fixed) != 5 or len(set(dev) & set(hold)) != 24
            or sum(r["images"] for r in dev.values()) != 1480 or sum(r["images"] for r in hold.values()) != 448
            or unified["exact_image_scores"] != 448 or unified["selection_sha256"] != controls["selection_sha256"]
            or set(controls["categories"]) != set(hold)):
        raise ValueError("Incomplete comparison")
    for name, r in hold.items():
        if (r["mode"] != ("previous" if name in fixed else dev[name]["mode"])
                or any(r["metrics"][k] != controls["categories"][name]["selected"][k] for k in PIXEL)):
            raise ValueError("Selected method or score mismatch for " + name)
    for k, v in unified["macro"].items():
        if mean(r["metrics"][k] for r in hold.values()) != v:
            raise ValueError("Wrong macro for " + k)
    for key, values in (("previous", unified["previous_macro"]), ("selected", unified["macro"])):
        if any(controls["macro_29"][key][k] != values[k] for k in PIXEL):
            raise ValueError("Inconsistent paired result")
    macro, old = unified["macro"], unified["previous_macro"]
    diff = 100 * (macro["pixel_ap"] - old["pixel_ap"])
    result = "达到" if macro["pixel_ap"] >= .25 else "未达到"
    counts = Counter(hold[c]["mode"] for c in hold if c not in fixed)
    wins = sum(r["scores"]["full"]["pixel_ap"] > r["scores"]["tiles"]["pixel_ap"] for r in dev.values())
    losses = sum(r["scores"]["full"]["pixel_ap"] < r["scores"]["tiles"]["pixel_ap"] for r in dev.values())
    changed = [r["difference"]["pixel_ap"] for r in hold.values() if r["mode"] != "previous"]
    lines = [
        "# 本机 DINOv2 + PatchCore 全图与裁图对照", "",
        f"29 类、448 张保留图通过统一入口重新预测，像素 AP 从 {old['pixel_ap']:.2%} 变为 **{macro['pixel_ap']:.2%}**"
        f"（{diff:+.2f} 个百分点），{result} 25% 目标。像素 F1 从 {old['pixel_f1']:.2%} 变为 {macro['pixel_f1']:.2%}。",
        "", "## 两种输入方式的效果", "",
        "原先的五类 DINOv2 裁图模型保持不动，陶瓷片继续使用亮度增强。下表中的全图和裁图只改变新增类别。"
        "开发集的 25 类共 1,480 张，包含只有开发图的织带。保留集的 29 类包括原五类和新增的 24 类。各列按类别等权平均。",
        "", "| 新增类方案 | 25 类开发 AP | 25 类开发 F1 | 24 类保留 AP | 29 类保留 AP | 29 类保留 F1 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for mode, label in LABEL.items():
        a, b, c = selection["macro"][mode], controls["macro_24"][mode], controls["macro_29"][mode]
        lines.append(f"| {label} | {a['pixel_ap']:.2%} | {a['pixel_f1']:.2%} | {b['pixel_ap']:.2%} | "
                     f"{c['pixel_ap']:.2%} | {c['pixel_f1']:.2%} |")
    lines += [
        "", f"开发集有 {wins} 类全图更高、{losses} 类裁图更高、{25-wins-losses} 类持平。"
        "每类选开发集像素 AP 最高的一种，同分依次优先原模型、全图、裁图。只使用正常训练图建立特征库。"
        "两个输入方案均用长边 256、DINOv2 ViT-S/14 第 6 和 12 层。裁图为四角重叠窗口，宽高各取原图的 60%。",
        "", f"新增 24 个有保留图的类别中，{counts['full']} 类使用全图，{counts['tiles']} 类使用裁图，"
        f"{counts['previous']} 类沿用原模型。更换模型后，保留集 AP 有 {sum(v>0 for v in changed)} 类提高、"
        f"{sum(v<0 for v in changed)} 类下降。选择在保留集评测前冻结，没有根据保留集结果回调。", "",
        "## 新增类别的像素 AP", "",
        "| 产品 | 开发图 | 开发原方案 | 开发全图 | 开发裁图 | 冻结选择 | 保留图 | 保留原方案 | 保留全图 | 保留裁图 | 保留选定 | 变化（百分点） |",
        "| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in sorted(dev, key=lambda n: -hold[n]["difference"]["pixel_ap"] if n in hold else 100):
        d = dev[name]
        cells = [name, str(d["images"])] + [f"{d['scores'][m]['pixel_ap']:.2%}" for m in ("previous", "full", "tiles")]
        cells += [LABEL[d["mode"]]]
        if name in hold:
            vals = controls["categories"][name]
            cells += [str(hold[name]["images"])] + [f"{vals[m]['pixel_ap']:.2%}" for m in LABEL]
            cells += [f"{100 * hold[name]['difference']['pixel_ap']:+.2f}"]
        else:
            cells += ["0"] + ["—"] * 5
        lines.append("| " + " | ".join(cells) + " |")
    lines += [
        "", "## 验证范围", "",
        f"- 整图 AP {macro['image_ap']:.2%}，整图 F1 {macro['image_f1']:.2%}。448 个整图分数与上轮逐张相同。"
        f"沿用检查点的 {unified['exact_unchanged_maps']} 张图与上轮热图逐像素相同。",
        "- 统一入口按类别载入单个模型文件，仅输入匿名图片。选定组合逐张实跑。两个统一策略的对照使用相同类别的已测结果，"
        "并对缺少的输入方式单独推理，按类别合算。已测模型没有重复计入。",
        "- 官方离线函数将热图和掩码对齐到长边 512。像素 F1 取 PR 曲线上最大值。"
        "本次仅测本机定位和整图指标。保留集以前使用过，少数类别只有一两张缺陷图，线上排名和未知样本表现仍需另行验证。",
        "", "[开发集与冻结配置](selection.json) · [统一入口实测](unified.json) · [各类全图和裁图对照](controls.json)",
        "", "## 复跑", "",
        "在项目根目录使用本地数据、固定划分、原五类统一模型和官方权重。下列命令适用于新的输出目录。"
        "若已存在历史结果，请使用新的目录，并同步修改后续输入参数。", "",
        "```powershell",
        "python -u src/compare_dino_patchcore.py --out runs/stage6/dino_expand_v1 --threads 2 --modes full tiles --categories " + " ".join(sorted(dev)),
        "python src/select_dino_modes.py",
        "python -u src/run_dino_expansion.py",
        "python -u src/compare_dino_controls.py",
        "python src/summarize_dino_expansion.py",
        "```", "",
    ]
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--selection", type=Path, default=Path("runs/stage6/dino_expand_v1/selection.json"))
    p.add_argument("--unified", type=Path, default=Path("runs/stage6/unified_dino_expanded"))
    p.add_argument("--controls", type=Path, default=Path("runs/stage6/dino_expanded_controls"))
    p.add_argument("--out", type=Path, default=Path("reports/dino-expansion"))
    args = p.parse_args()
    unified = read(args.unified / "summary.json")
    if sha256(args.selection.read_bytes()).hexdigest() != unified["selection_sha256"]:
        raise ValueError("Selection was modified")
    for name, r in unified["categories"].items():
        folder = args.unified / name
        if (read(folder / "metrics.json") != r or len(list((folder / "display").glob("*.json"))) != r["images"]
                or len(list((folder / "input/pred/pred_maps/test").glob("*.npy"))) != r["images"]):
            raise ValueError("Missing or inconsistent unified outputs for " + name)
    body = render(read(args.selection), unified, read(args.controls / "summary.json"))
    args.out.mkdir(exist_ok=True, parents=True)
    for src, name in ((args.selection, "selection"), (args.unified / "summary.json", "unified"),
                      (args.controls / "summary.json", "controls")):
        shutil.copyfile(src, args.out / (name + ".json"))
    (args.out / "README.md").write_text(body, encoding="utf-8")
    print(body.splitlines()[2])


if __name__ == "__main__":
    main()
