"""Measure decoding and inference for selected methods on the same original PNGs."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
import torch

from baseline import load_model
from omni_ad import load_rgb
from predict import display_polygons


DEFAULT_METHODS = ("baseline", "patchcore", "tiles")


def summarize(rows):
    total = [row["total_ms"] for row in rows]
    return dict(images=len(rows), median_ms=float(np.median(total)), p95_ms=float(np.percentile(total, 95)),
                over_100_ms=sum(value > 100 for value in total),
                decode_median_ms=float(np.median([row["decode_ms"] for row in rows])),
                after_decode_median_ms=float(np.median([row["after_decode_ms"] for row in rows])),
                measurements=rows)


def measure_category(args, category_dir, sync):
    selected = json.loads((category_dir / "selection.json").read_text(encoding="utf-8"))
    # Only the opaque identifier and image path enter the timing loop.
    inputs = [(row["id"], args.data_root / row["image"]) for row in selected]
    models = {tag: load_model(category_dir / f"{tag}.bin", args.device) for tag in args.methods}
    results = {tag: [] for tag in args.methods}
    for model in models.values():
        for _ in range(3):
            model.predict(Image.new("RGB", (model.image_size, model.image_size)))
    for index, (image_id, path) in enumerate(inputs):
        offset = index % len(args.methods)
        order = args.methods[offset:] + args.methods[:offset]
        for tag in order:
            sync()
            start = perf_counter()
            image = load_rgb(path)
            decoded = perf_counter()
            score, amap = models[tag].predict(image)
            display_polygons(image, score, amap, 0.5, image_id)
            sync()
            end = perf_counter()
            results[tag].append(dict(image=image_id, total_ms=(end - start) * 1000, decode_ms=(decoded - start) * 1000,
                                     after_decode_ms=(end - decoded) * 1000))
    return {tag: summarize(rows) for tag, rows in results.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--methods", nargs="+", choices=(*DEFAULT_METHODS, "fused", "fine"), default=DEFAULT_METHODS)
    args = parser.parse_args()
    if len(set(args.methods)) != len(args.methods):
        parser.error("--methods must list distinct methods")
    torch.set_num_threads(2)
    sync = torch.cuda.synchronize if args.device == "cuda" else lambda: None
    report = dict(device=args.device, gpu=torch.cuda.get_device_name() if args.device == "cuda" else None,
                  warmup=3, timing="PNG decode through polygon generation; excludes result writes and warmup",
                  categories={})
    for category_dir in sorted(args.models.iterdir()):
        print(f"Measuring {category_dir.name}", flush=True)
        report["categories"][category_dir.name] = measure_category(args, category_dir, sync)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)


if __name__ == "__main__":
    main()
