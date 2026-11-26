"""Illustrate three localization failures and one image-ranking pair from the development set."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from omni_ad import load_rgb


def candidates(row):
    case = Path(row["run_directory"])
    selection = json.loads((case / "selection.json").read_text(encoding="utf-8"))
    pred = json.loads((case / "pred/pred.json").read_text(encoding="utf-8"))
    for s in selection:
        p = pred[f"test/{s['id']}.png"]
        yield {**s, "score": p["anomaly_score"], "map": case / "pred" / p["anomaly_map"]}


def read_map_and_mask(sample, root):
    amap = np.load(sample["map"], allow_pickle=False)
    if sample["mask"]:
        with Image.open(root / sample["mask"]) as source:
            mask = np.asarray(source.convert("L")) > 0
    else:
        mask = np.zeros_like(amap, dtype=bool)
    if mask.shape != amap.shape:
        raise ValueError(f"Misaligned map: {sample['image']}")
    return amap, mask


def select_cases(rows, root):
    selected = []
    for r in sorted(rows, key=lambda r: r["pixel_ap"])[:3]:
        loc = []
        for sample in candidates(r):
            if sample["label"]:
                amap, mask = read_map_and_mask(sample, root)
                cutoff = np.quantile(amap, 0.99)
                hit = (amap >= cutoff) & mask
                loc.append({**sample, "coverage": hit.sum() / mask.sum(), "area": mask.mean()})
        # On equal coverage prefer the larger defect, then the file name.
        selected.append(min(loc, key=lambda s: (s["coverage"], -s["area"], s["image"])))
    weakest = min(rows, key=lambda r: r["image_ap"])
    group = list(candidates(weakest))
    selected.append(max((s for s in group if not s["label"]), key=lambda s: s["score"]))
    selected.append(min((s for s in group if s["label"]), key=lambda s: s["score"]))
    return selected


def illustrate(selected, root, out):
    font_path = Path("C:/Windows/Fonts/msyh.ttc")
    if not font_path.is_file():
        font_path = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    font = ImageFont.truetype(str(font_path), 18)
    canvas = Image.new("RGB", (980, 52 + 218 * len(selected)), "#fafafa")
    draw = ImageDraw.Draw(canvas)
    for col, label in enumerate(("Input", "Ground truth (white)", "Anomaly score (0–1)")):
        draw.text((20 + col*320, 10), label, font=font, fill="#243748")
    lines = ["# 第四阶段 · 开发集难例", "",
             "图中从左到右为原图、官方标注（白色表示缺陷）和异常热图（固定 0–1 色标，暖色分数高）。", "",
             "前三行取像素 AP 最低的三个产品。对每张异常图，取模型分数位于该图最高 1% 的区域，"
             "统计它覆盖了多少标注像素。每类展示覆盖率最低的一张，覆盖率相同时选标注面积占比较大的图。"
             "分数并列时计入边界像素。后两行是整图 AP 最低产品中得分最高的正常图、得分最低的异常图。", "",
             "| 类别 | 文件 | 标签 | 整图异常分数 | 缺陷面积占比 | 高分区覆盖标注 |",
             "| --- | --- | --- | ---: | ---: | ---: |"]
    for i, sample in enumerate(selected):
        rgb = load_rgb(root / sample["image"])
        amap, mask = read_map_and_mask(sample, root)
        heat = cv2.cvtColor(cv2.applyColorMap((np.clip(amap, 0, 1)*255).astype(np.uint8), cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)
        tiles = (rgb, Image.fromarray(mask).convert("RGB"), Image.fromarray(heat))
        y = 50 + i*218
        for col, tile in enumerate(tiles):
            tile.thumbnail((300, 166), Image.Resampling.NEAREST if col == 1 else Image.Resampling.LANCZOS)
            x = 18 + col*320
            draw.rectangle((x, y, x+300, y+166), fill="#e8ebed")
            canvas.paste(tile, (x+(300-tile.width)//2, y+(166-tile.height)//2))
        draw.text((18, y+174), f"{sample['image']}    score {sample['score']:.3f}", font=font, fill="#243748")
        cov = f"{sample['coverage']:.2%}" if "coverage" in sample else "—"
        tag = "异常" if sample["label"] else "正常"
        lines.append(f"| {sample['category']} | {sample['image']} | {tag} | {sample['score']:.4f} | {mask.mean():.3%} | {cov} |")
    lines.extend(["", f"最后两张图属于同一产品，正常图得分 {selected[-2]['score']:.4f}，异常图得分 {selected[-1]['score']:.4f}。"
                  "这组样本可用于比较更换特征后整图排序是否改善。", "",
                  "![原图、官方标注与异常热图](./开发集难例.png)", ""])
    canvas.save(out / "开发集难例.png")
    (out / "开发集难例.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    args = parser.parse_args()
    rows = json.loads(args.result.read_text(encoding="utf-8"))["categories"]
    illustrate(select_cases(rows, args.data_root), args.data_root, args.result.parent)


if __name__ == "__main__":
    main()
