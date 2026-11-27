"""Check complete, disjoint CPU baseline runs against the fixed split and summarize them."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean

import numpy as np


METRICS = ("pixel_ap", "pixel_f1", "pixel_aupro", "image_ap", "image_f1")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def summarize(split_file, data_root, runs, image_size=256):
    split_bytes = split_file.read_bytes()
    split_sha = sha256(split_bytes).hexdigest()
    split = json.loads(split_bytes)
    development = defaultdict(dict)
    for row in split["development"]:
        image_id = sha256(row["image"].encode()).hexdigest()[:20]
        if image_id in development[row["category"]]:
            raise ValueError(f"Duplicate development image: {row['image']}")
        development[row["category"]][image_id] = {**row, "id": image_id}
    holdout = {row["image"] for row in split["holdout"]}
    rows, latencies, common = {}, [], {}
    for run in runs:
        config = read(run / "config.json")
        hashes = {Path(k.replace(chr(92), "/")).name: v for k, v in read(run / "source_hashes.json").items()}
        signature = {k: hashes[k] for k in ("eval_offline.py", "metrics.py", "resnet18-f37072fd.pth")}
        signature["split_sha256"] = split_sha
        if split_sha not in hashes.values() or (common and common != signature):
            raise ValueError(f"Incompatible weights, evaluator or split in {run}")
        common = signature
        if (config["device"], config["image_size"], config["seed"], config.get("feature_mode", "layer2"),
                config["train_images_per_category"], config["development_images_per_label"]) != ("cpu", image_size, 0, "layer2", 0, 0):
            raise ValueError(f"Incompatible baseline config in {run}")
        for category in config["categories"]:
            case = run / category
            selection = read(case / "selection.json")
            expected = development.get(category, {})
            if (category in rows or not expected or len(selection) != len(expected)
                    or {s["id"]: s for s in selection} != expected
                    or any(s["image"] in holdout for s in selection)):
                raise ValueError(f"Selection differs from fixed development split: {case}")
            train = read(case / "model/training.json")
            normal_dir = data_root / category / "train/good"
            train_paths = [Path(*Path(p.replace(chr(92), "/")).parts[-4:]) for p in train["normal_images"]]
            if (train_paths != [p.relative_to(data_root) for p in sorted(normal_dir.glob("*.png"))]
                    or train["weights_sha256"] != signature["resnet18-f37072fd.pth"]
                    or (train["device"], train["image_size"], train.get("feature_mode", "layer2")) != ("cpu", image_size, "layer2")):
                raise ValueError(f"Training data or settings differ: {case}")
            result = read(case / "evaluation/result.json")
            infer = read(case / "pred/inference.json")
            times = [r["milliseconds"] for r in infer["images"]]
            if (not infer["state_unchanged"] or infer["device"] != "cpu" or len(times) != len(expected)
                    or {r["image"] for r in infer["images"]} != {k + ".png" for k in expected}
                    or result["config"]["resize_long_edge"] != 512
                    or any(result["meta"][k] != len(expected) for k in ("n_matched", "n_total_dataset", "n_total_pred"))):
                raise ValueError(f"Inference or evaluation incomplete: {case}")
            metrics = {k: result["result"][k] for k in METRICS}
            if not all(math.isfinite(x) and 0 <= x <= 1 for x in metrics.values()):
                raise ValueError(f"Invalid metrics: {case}")
            latencies.extend(times)
            rows[category] = dict(category=category, train=len(train_paths), dev=len(selection),
                                  abnormal=sum(s["label"] for s in selection), **metrics,
                                  train_seconds=train["training_seconds_including_io_load_and_save"],
                                  mean_ms=mean(times), p95_ms=float(np.percentile(times, 95)),
                                  run_directory=str(case.resolve()))
    if rows.keys() != development.keys():
        raise ValueError(f"Missing categories: {sorted(development.keys() - rows.keys())}")
    return dict(sources=common, categories=[rows[k] for k in sorted(rows)], holdout_count=len(holdout),
                macro={m: mean(row[m] for row in rows.values()) for m in METRICS},
                per_image_over_100_ms=sum(t > 100 for t in latencies),
                per_image_mean_ms=mean(latencies), per_image_p95_ms=float(np.percentile(latencies, 95)))


def write_report(report, out):
    rows = report["categories"]
    dev = sum(r["dev"] for r in rows)
    train = sum(r["train"] for r in rows)
    bad = sum(r["abnormal"] for r in rows)
    average = report["macro"]
    lines = ["# 第四阶段 · 30 类单层基线", "",
             f"冻结 ResNet-18 的 layer2，输入长边 256，每个产品用自己的正常图拟合。共 {train:,} 张正常训练图。"
             f"官方离线脚本匹配 {dev:,} 张开发图，其中正常 {dev-bad:,} 张、异常 {bad:,} 张。"
             f"保留集 {report['holdout_count']} 张未参与。", "",
             "饺子和陶瓷片沿用此前全量正常图的实测，另外 28 类本轮补测。已逐类核对训练文件、开发图及标注清单、"
             "权重与官方评测脚本摘要、匹配数及推理前后的模型状态。评测长边为 512。", "",
             "## 开发集成绩", "",
             "下表是逐类计算后等权平均的内部指标。F1 为官方脚本在该类上的最大 F1。", "",
             "| 像素 AP | 像素 F1 | 像素 AUPRO | 整图 AP | 整图 F1 |",
             "| ---: | ---: | ---: | ---: | ---: |",
             "| " + " | ".join(f"{average[k]:.4f}" for k in METRICS) + " |", "",
             "## 各产品结果", "",
             "| 产品 | 训练 | 开发正常 | 开发异常 | 像素 AP | 像素 F1 | AUPRO | 整图 AP | 整图 F1 | CPU 训练秒 | CPU 推理均值 ms | CPU P95 ms |",
             "| --- | " + " ---: |" * 11]
    for row in rows:
        cells = [row["category"], str(row["train"]), str(row["dev"]-row["abnormal"]), str(row["abnormal"]),
                 *(f"{row[k]:.4f}" for k in METRICS), *(f"{row[k]:.1f}" for k in ("train_seconds", "mean_ms", "p95_ms"))]
        lines.append("| " + " | ".join(cells) + " |")
    lines.extend(["", f"逐图合计，CPU 推理均值 {report['per_image_mean_ms']:.1f} ms，P95 为 {report['per_image_p95_ms']:.1f} ms，"
                  f"{report['per_image_over_100_ms']:,} / {dev:,} 张超过 100 ms。"
                  "推理计时含读图、预处理、模型计算、原尺寸恢复和轮廓提取，结果写盘及模型加载另计。"
                  "训练计时含权重加载、正常图拟合和模型保存。", "",
                  "webbing 的开发集仅 3 张，应结合原图单独解读。定位与整图排序的难例见[原图、标注与热图对照](./开发集难例.md)。", ""])
    if "gpu" in report:
        gpu = report["gpu"]
        lines.extend(["## 服务器 GPU 复跑", "",
                      f"单卡 {gpu['card']}，PyTorch {gpu['torch']}，CUDA {gpu['cuda']}。按相同划分重新拟合、推理。"
                      "显存为 PyTorch 分配器峰值，已分配和已预留分别列出。推理耗时与 CPU 表的计时边界相同。", "",
                      "| 产品 | 训练秒 | 推理均值 ms | 推理 P95 ms | 训练已分配 / 已预留 MiB | 推理已分配 / 已预留 MiB |",
                      "| --- | ---: | ---: | ---: | ---: | ---: |"])
        for r in sorted(gpu["categories"], key=lambda r: r["category"]):
            lines.append(f"| {r['category']} | {r['train_seconds']:.1f} | {r['infer_mean_ms']:.1f} | {r['infer_p95_ms']:.1f} | "
                         f"{r['train_peak_allocated_mib']:.1f} / {r['train_peak_reserved_mib']:.1f} | "
                         f"{r['infer_peak_allocated_mib']:.1f} / {r['infer_peak_reserved_mib']:.1f} |")
    else:
        lines.extend(["## 服务器 GPU 实测", "", "30 类 GPU 训练、推理耗时及显存待实测。第三阶段两类小样本的显存记录单独保留。", ""])
    (out / "30类基线报告.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "30类基线结果.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--gpu", type=Path, help="Completed CUDA resources.json for the same split")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = summarize(args.split, args.data_root, args.runs)
    if args.gpu:
        gpu = read(args.gpu)
        expected = {(r["category"], r["train"], r["dev"]) for r in report["categories"]}
        actual = {(r["category"], r["n_train"], r["n_development"]) for r in gpu["categories"]}
        if (actual != expected or len(actual) != len(gpu["categories"])
                or gpu["split_sha256"] != report["sources"]["split_sha256"]
                or gpu["weights_sha256"] != report["sources"]["resnet18-f37072fd.pth"]):
            raise ValueError("GPU sample counts, split or weights differ from CPU run")
        report["gpu"] = gpu
    args.out.mkdir(parents=True, exist_ok=True)
    write_report(report, args.out)


if __name__ == "__main__":
    main()
