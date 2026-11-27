"""Verify paired full-development runs and report the effect of input resolution."""

import argparse
import json
from pathlib import Path
from statistics import mean

from summarize_stage4 import METRICS, read, summarize


LABELS = ("像素 AP", "像素 F1-max", "像素 AUPRO", "整图 AP", "整图 F1-max")
PILOT = {"infusion_bottle_bottom5", "capacitor1"}


def gpu_summary(resources, cpu, size):
    if (resources.get("image_size", 256) != size
            or resources["split_sha256"] != cpu["sources"]["split_sha256"]
            or resources["weights_sha256"] != cpu["sources"]["resnet18-f37072fd.pth"]):
        raise ValueError(f"GPU {size} uses a different model size, split, or weights")
    target = [(r["category"], r["train"], r["dev"]) for r in cpu["categories"]]
    rows = resources["categories"]
    actual = [(r["category"], r["n_train"], r["n_development"]) for r in rows]
    if sorted(actual) != sorted(target):
        raise ValueError("GPU sample counts differ from the verified CPU run")
    return dict(card=resources["card"], mean_ms=sum(r["infer_mean_ms"]*r["n_development"] for r in rows)/sum(r["dev"] for r in cpu["categories"]),
                p95_ms=resources.get("p95_ms"), over_100_ms=resources.get("over_100_ms"),
                train_peak_mib=max(r["train_peak_allocated_mib"] for r in rows),
                infer_peak_mib=max(r["infer_peak_allocated_mib"] for r in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("split", "data-root", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    for size in (256, 384):
        parser.add_argument(f"--runs-{size}", type=Path, nargs="+", required=True)
        parser.add_argument(f"--gpu-{size}", type=Path)
    args = parser.parse_args()
    old = summarize(args.split, args.data_root, args.runs_256)
    new = summarize(args.split, args.data_root, args.runs_384, 384)
    if old["sources"] != new["sources"]:
        raise ValueError("Incompatible evaluator, split or weights between runs")
    rows = []
    for a, b in zip(old["categories"], new["categories"], strict=True):
        if any(a[k] != b[k] for k in ("category", "dev", "train", "abnormal")):
            raise ValueError("Unpaired product or sample counts")
        rows.append(dict(category=a["category"], train=a["train"], dev=a["dev"],
                         baseline={m:a[m] for m in METRICS}, candidate={m:b[m] for m in METRICS},
                         delta={m:b[m]-a[m] for m in METRICS},
                         cpu_train_s=[a["train_seconds"], b["train_seconds"]],
                         cpu_mean_ms=[a["mean_ms"], b["mean_ms"]], cpu_p95_ms=[a["p95_ms"], b["p95_ms"]]))
    extra = [r for r in rows if r["category"] not in PILOT]
    output = dict(sources=old["sources"], categories=rows, macro_256=old["macro"], macro_384=new["macro"],
                  holdout=old["holdout_count"], gpu={})
    lines = ["# 30 类输入尺寸对照", "",
             f"冻结 ResNet-18 layer2，按产品从 {sum(r['train'] for r in rows):,} 张正常图拟合。"
             f"两个尺寸分别匹配相同的 {sum(r['dev'] for r in rows):,} 张开发图。{old['holdout_count']} 张保留图留待最终验证。"
             "权重、随机种子、官方评测脚本和评测长边 512 一致。两类先导结果沿用上一轮。", "",
             "## 开发集成绩", "", "各产品等权平均。变化为 384 减去 256。升降统计以 0.000001 为相同容差。"
             "单列其余 28 类，用于观察结果能否推广至先导实验之外的产品。", "",
             "| 指标 | 256 | 384 | 变化 | 上升 / 相同 / 下降 | 其余 28 类平均变化 |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for metric, label in zip(METRICS, LABELS):
        diff = [r["delta"][metric] for r in rows]
        up, down = sum(x > 1e-6 for x in diff), sum(x < -1e-6 for x in diff)
        lines.append(f"| {label} | {old['macro'][metric]:.4f} | {new['macro'][metric]:.4f} | {mean(diff):+.4f} | "
                     f"{up} / {len(diff)-up-down} / {down} | {mean(r['delta'][metric] for r in extra):+.4f} |")
    lines += ["", "## 逐类 384 成绩", "", "括号内为相对 256 的变化。webbing 只有 3 张开发图。", "",
              "| 产品 | 正常训练 / 开发 | " + " | ".join(LABELS) + " |", "| --- |" + " ---: |" * 6]
    for r in rows:
        cells = [r["category"], f"{r['train']} / {r['dev']}"]
        cells.extend(f"{r['candidate'][m]:.4f} ({r['delta'][m]:+.4f})" for m in METRICS)
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "## 资源实测", "",
              f"CPU 单图均值由 {old['per_image_mean_ms']:.1f} ms 变为 {new['per_image_mean_ms']:.1f} ms，"
              f"P95 由 {old['per_image_p95_ms']:.1f} ms 变为 {new['per_image_p95_ms']:.1f} ms。"]
    for size, record, path in ((256, old, args.gpu_256), (384, new, args.gpu_384)):
        if path:
            gpu = gpu_summary(read(path), record, size)
            output["gpu"][str(size)] = gpu
            lines += ["", f"长边 {size}，{gpu['card']}，单图均值 {gpu['mean_ms']:.1f} ms。"
                      f"训练和推理峰值分配显存分别为 {gpu['train_peak_mib']:.1f}、{gpu['infer_peak_mib']:.1f} MiB。"]
            if gpu["p95_ms"] is not None:
                lines.append(f"全部开发图 P95 为 {gpu['p95_ms']:.1f} ms，{gpu['over_100_ms']} 张超过 100 ms。")
    lines += ["", "GPU 数据来自共享服务器不同时间的独立实测。推理计时含读图、预处理、计算、原尺寸恢复与轮廓生成，结果写盘另计。"
              "正式平台计时和 24 GB 容器仍待验收。", ""]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "30类输入尺寸对照.md").write_text("\n".join(lines), encoding="utf-8")
    (args.out / "30类输入尺寸对照.json").write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
