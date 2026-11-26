"""Show selected RGB inputs, evaluation masks and model predictions side by side."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from omni_ad import load_rgb


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads((args.run / "config.json").read_text(encoding="utf-8"))
    rows = []
    for category in config["categories"]:
        folder = args.run / category
        selection = json.loads((folder / "selection.json").read_text(encoding="utf-8"))
        predictions = json.loads((folder / "pred/pred.json").read_text(encoding="utf-8"))
        rows.extend((category, sample, predictions[f"test/{sample['id']}.png"]) for sample in selection)
    canvas = Image.new("RGB", (1260, 110 + 265 * len(rows)), "#f5f8fb")
    draw = ImageDraw.Draw(canvas)
    font_path = Path("C:/Windows/Fonts/msyh.ttc")
    if not font_path.exists():
        font_path = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    font = ImageFont.truetype(str(font_path), 20)
    title = ImageFont.truetype(str(font_path), 26)
    draw.text((24, 10), "Stage 3 / CPU baseline / selected development images", fill="#14283c", font=title)
    headings = ["Input RGB", "Ground truth (white=defect)", "Prediction (white=high)", "Heatmap overlay (red=high)"]
    for column, heading in enumerate(headings):
        draw.text((24 + column * 308, 58), heading, fill="#14283c", font=font)
    for index, (category, sample, pred) in enumerate(rows):
        image = load_rgb(args.data_root / sample["image"])
        if sample["mask"]:
            with Image.open(args.data_root / sample["mask"]) as source:
                mask = source.convert("RGB")
        else:
            mask = Image.new("RGB", image.size)
        amap = np.load(args.run / category / "pred" / pred["anomaly_map"], allow_pickle=False)
        if amap.shape != (image.height, image.width):
            raise ValueError("Prediction must match the original image dimensions")
        gray = (np.clip(amap, 0, 1) * 255).astype(np.uint8)
        heat = cv2.cvtColor(cv2.applyColorMap(gray, cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)
        overlay = Image.blend(image, Image.fromarray(heat), 0.45)
        images = [image, mask, Image.fromarray(gray).convert("RGB"), overlay]
        top = 100 + index * 265
        for column, tile in enumerate(images):
            tile.thumbnail((296, 218), Image.Resampling.LANCZOS)
            left = 24 + column * 308
            draw.rectangle((left, top, left + 296, top + 218), fill="#e0e8ef")
            canvas.paste(tile, (left + (296 - tile.width) // 2, top + (218 - tile.height) // 2))
        text = f"{category} / {sample['defect']} / {Path(sample['image']).name} / score={pred['anomaly_score']:.4f}"
        draw.text((24, top + 225), text, fill="#14283c", font=font)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(args.out)
    print(f"Saved {len(rows)} selected examples to {args.out}")


if __name__ == "__main__":
    main()
