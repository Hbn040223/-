"""Verify the fixed geometry controls and the integrated trial, then write the tables."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
from statistics import mean


NAMES = {"previous": "上版", "256_pair": "256 两层", "256_fusion": "256 四层",
         "336_pair": "336 两层", "336_fusion": "336 四层", "chosen": "开发集选定"}
METRICS = ("pixel_ap", "pixel_f1")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def report(frozen, actual, controls):
    tested = frozen["categories"]
    data = actual["categories"]
    previous, current = actual["previous_macro"], actual["macro"]
    count = len(tested)
    n = sum(data[k]["images"] for k in tested)
    assert tested.keys() == controls["categories"].keys() and len(data) == 29
    assert sum(r["images"] for r in data.values()) == actual["exact_image_scores"] == 448
    for key in current:
        assert current[key] == mean(r["metrics"][key] for r in data.values())
    for name, row in data.items():
        assert row["mode"] == tested.get(name, {}).get("mode", "previous")
        assert row["metrics"]["image_ap"] == row["previous"]["image_ap"]
        if name in tested:
            ref = controls["categories"][name][row["mode"]]
            if max(abs(ref[k]-row["metrics"][k]) for k in METRICS) > 1e-4:
                raise ValueError("Integrated results differ from the control for " + name)
        else:
            assert row["metrics"] == row["previous"]
    chosen = {k: mean(data[c]["metrics"][k] for c in tested) for k in METRICS}
    comparison = controls["macro"] | {"chosen": chosen}
    overall = controls["recomposed_29"] | {"chosen": current}
    ap = current["pixel_ap"]
    change = 100 * (ap - previous["pixel_ap"])
    target = "达到 45% 目标" if ap >= .45 else f"距 45% 还有 {100*(.45-ap):.2f} 个百分点"
    lines = [
        "# DINOv2 多层融合与高分辨率局部检测", "",
        f"本机统一入口实测 29 类、448 张保留图，像素 AP 从 {previous['pixel_ap']:.2%} 变为 **{ap:.2%}**"
        f"（{change:+.2f} 个百分点），{target}。像素 F1 从 {previous['pixel_f1']:.2%} 变为 {current['pixel_f1']:.2%}。", "",
        f"选择 {count} 类进行对照，共 {frozen['development_images']} 张开发图、{n} 张保留图。"
        f"其他 {29-count} 类保持上版。旧模型部分使用全图或 ResNet 统计，所以单独列出 256 两层裁图对照。", "",
        "## 定位结果", "",
        f"| 方法 | {count} 类开发 AP | {count} 类保留 AP | {count} 类保留 F1 | 29 类保留 AP | 29 类保留 F1 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m, label in NAMES.items():
        d, b, c = frozen["macro"][m], comparison[m], overall[m]
        lines.append(f"| {label} | {d['pixel_ap']:.2%} | {b['pixel_ap']:.2%} | {b['pixel_f1']:.2%} | "
                     f"{c['pixel_ap']:.2%} | {c['pixel_f1']:.2%} |")
    lines += [
        "", "两层使用第 6、12 层，四层使用第 3、6、9、12 层。各层 patch token 归一化后等权拼接，"
        "按类别分别建立 2,048 条正常特征的近邻库。四角重叠裁图的宽高均取原图 60%，每个窗口长边分别为 256 和 336。"
        "同一尺寸共享前向提取的特征，建库时使用相同的抽样位置。", "",
        "每类按开发集像素 AP 在上版、256 四层、336 两层、336 四层之间选择，同分优先保留上版。"
        "256 两层是上轮已经比较过的对照。冻结后复跑统一入口，另对试验类别独立计算四组保留集结果，未按保留集重新选型。"
        "四种固定方法的 29 类数据按类别与未变更部分合算。选定方案的 29 类数据来自统一入口全量实测。", "",
        "## 逐类保留集像素 AP", "",
        "| 类别 | 图数 | 上版 | 256 两层 | 256 四层 | 336 两层 | 336 四层 | 开发集选定 | 实测 | 变化（百分点） |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |",
    ]
    for c in sorted(tested, key=lambda k: -data[k]["difference"]["pixel_ap"]):
        row = data[c]
        cells = [c, str(row["images"])] + [f"{controls['categories'][c][m]['pixel_ap']:.2%}" for m in NAMES if m != "chosen"]
        cells += [NAMES[row["mode"]], f"{row['metrics']['pixel_ap']:.2%}", f"{100*row['difference']['pixel_ap']:+.2f}"]
        lines.append("| " + " | ".join(cells) + " |")
    lines += [
        "", f"整图 AP 保持 {current['image_ap']:.2%}，整图 F1 保持 {current['image_f1']:.2%}。"
        f"448 个整图分数与上版逐张相同，沿用上版的 {actual['exact_unchanged_maps']} 张热图逐像素相同。"
        "像素评测使用官方离线长边 512 和最大 F1。该保留集已多次使用，小样本类别波动较大，未测线上成绩和 GPU 时延。", "",
        "[开发集与冻结选择](frozen.json) · [保留集四组对照](controls.json) · [统一入口实测](unified.json)", "",
        "## 本机复跑", "", "使用本机数据、原始权重及上版统一入口运行目录。使用新的输出路径避免覆盖已有实验。", "",
        "```powershell",
    ]
    for threads in (4, 2):
        cats = [c for c in tested if read(Path(f"runs/stage6/dino_layers_v1/{c}_256.json"))["config"]["threads"] == threads]
        if cats:
            lines.append(f"python -u src/dino_local_study.py --threads {threads} --categories " + " ".join(cats))
    lines += ["python src/run_local_study.py --freeze-only", "python -u src/run_local_study.py",
              "python -u src/compare_local_holdout.py", "python src/summarize_local_study.py", "```", ""]
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("reports/dino-local-study"))
    args = p.parse_args()
    root = Path("runs/stage6")
    src = {"frozen": root / "dino_layers_v1/frozen.json", "controls": root / "dino_layers_controls/summary.json",
           "unified": root / "unified_layers_v1/summary.json"}
    controls, actual = read(src["controls"]), read(src["unified"])
    fingerprint = sha256(src["frozen"].read_bytes()).hexdigest()
    assert fingerprint == actual["selection_sha256"] == controls["selection_sha256"]
    for category, row in actual["categories"].items():
        folder = src["unified"].parent / category
        assert read(folder / "metrics.json") == row
        assert len(list((folder / "input/pred/pred_maps/test").glob("*.npy"))) == row["images"]
    body = report(read(src["frozen"]), actual, controls)
    args.out.mkdir(exist_ok=True, parents=True)
    for name, path in src.items():
        shutil.copyfile(path, args.out / (name+".json"))
    (args.out / "README.md").write_text(body, encoding="utf-8")
    print(body.splitlines()[2])


if __name__ == "__main__":
    main()
