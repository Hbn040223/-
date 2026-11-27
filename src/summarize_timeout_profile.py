"""Write a paired latency report from the CUDA and PNG profiling records."""

import argparse
import json
from pathlib import Path
from statistics import median

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("timings", "io", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--decoder-pair", type=Path)
    args = parser.parse_args()
    record = json.loads(args.timings.read_text(encoding="utf-8"))
    io = json.loads(args.io.read_text(encoding="utf-8"))
    if set(record["products"]) != set(record["selection"]) or set(io) != set(record["products"]):
        raise ValueError("Missing product results")
    n = record["repeats"]
    lines = ["# 长边 256 的超时定位", "",
             f"按历史超过 100 ms 的张数取前三类，并选零超时样本最多的产品作对照。"
             f"每类取历史最快、中位位置、次慢、最慢各一张，在同一张 {record['gpu']} 上预热后重复 {n} 轮。"
             "每轮轮换图片和计时方式的先后。文件入口从读取 PNG 到轮廓输出，RGB 入口使用预先解码的同一张图，写盘单独计时。"
             "首轮逐图核对整图分数及像素图（相对和绝对容差均为 1e-6），并核对轮廓完全一致。", "",
             "## 单图延迟", "", "下表的三个入口均为整程计时。单位 ms。最后一列是文件入口超过 100 ms 的观测数。", "",
             "| 产品 | 文件入口中位 / P95 | RGB 入口中位 / P95 | 免 RGB 副本中位 / P95 | 超时观测 |",
             "| --- | ---: | ---: | ---: | ---: |"]
    seg = []
    aux = []
    for category, product in record["products"].items():
        samples = product["samples"]
        values = {}
        expected = {(r["image"], i) for r in record["selection"][category] for i in range(1, n+1)}
        for mode in ("file", "rgb", "avoid_copy", "segments"):
            rows = [r for r in samples if r["mode"] == mode]
            if {(r["image"],r["repeat"]) for r in rows} != expected or len(rows) != len(expected) or not product["state_unchanged"]:
                raise ValueError(f"Incomplete profile for {category}/{mode}")
            values[mode] = [r["ms"] for r in rows]
        stat = [f"{median(values[m]):.1f} / {np.percentile(values[m],95):.1f}" for m in ("file", "rgb", "avoid_copy")]
        lines.append(f"| {category} | " + " | ".join(stat) + f" | {sum(x>100 for x in values['file'])}/{len(expected)} |")
        sections = [r["segments_ms"] for r in samples if r["mode"] == "segments"]
        keys = ("read_decode","resize_prepare","transfer_to_device","features","score_restore_to_host","validate_contours")
        seg.append(f"| {category} | " + " | ".join(f"{median(r[k] for r in sections):.1f}" for k in keys) + " |")
        records = io[category]
        if ({r["image"] for r in records} != {x[0] for x in expected} or len(records) != 6 * len(expected)//n):
            raise ValueError(f"Missing I/O samples for {category}")
        keys = ("cached_read_ms","pillow_ms","opencv_ms","write_ms")
        aux.append(f"| {category} | " + " | ".join(f"{median(r[k] for r in records if k in r):.1f}" for k in keys)
                   + f" | {'是' if all(r['opencv_same_rgb'] for r in records) else '否'} |")
    lines += ["", "## 分段耗时中位数（ms）", "",
              "| 产品 | 读图解码 | 缩放补边 | 传入 GPU | 特征提取 | 打分、恢复及传回 | 检查与轮廓 |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: |", *seg,
              "", "每个 GPU 环节单独同步。各段中位数与整程中位数分别统计。", "",
              "## 单独测量读盘、解码和写盘（ms）", "",
              "| 产品 | 已缓存文件读取 | 内存 PNG 用 Pillow 解码 | 内存 PNG 用 OpenCV 解码 | 写分数图和轮廓 | 两种解码 RGB 完全一致 |",
              "| --- | ---: | ---: | ---: | ---: | --- |", *aux, "",
              "内存解码两种顺序交替，每图各 6 次。写盘每图一次，记录应用写文件返回的时间。"
              "样本按历史时延选取，重复测量用于诊断，不代表全量开发图的超时率。"]
    if args.decoder_pair:
        paired = json.loads(args.decoder_pair.read_text(encoding="utf-8"))
        if paired["selection"] != record["selection"] or set(paired["products"]) != set(record["products"]):
            raise ValueError("Unpaired decoder comparison")
        lines += ["", "## 替换解码器后的整程耗时", "",
                  "同卡同图从 PNG 到轮廓输出，交替顺序复测。两种入口在首轮逐图校验 RGB、整图分数、异常图及轮廓。", "",
                  "| 产品 | 解码器 | 中位数 ms | P95 ms | 超过 100 ms |",
                  "| --- | --- | ---: | ---: | ---: |"]
        for category, product in paired["products"].items():
            required = {(r["image"], i) for r in record["selection"][category] for i in range(1, paired["repeats"]+1)}
            for mode, label in (("file", "Pillow"), ("opencv", "OpenCV")):
                subset = [r for r in product["samples"] if r["mode"] == mode]
                if ({(r["image"], r["repeat"]) for r in subset} != required or len(subset) != len(required)
                        or not product["state_unchanged"]):
                    raise ValueError(f"Incomplete paired timings for {category}/{mode}")
                ms = [r["ms"] for r in subset]
                lines.append(f"| {category} | {label} | {median(ms):.1f} | {np.percentile(ms,95):.1f} | "
                             f"{sum(x > 100 for x in ms)}/{len(ms)} |")
    args.out.write_text("\n".join(lines)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
