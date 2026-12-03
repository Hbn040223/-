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
    if args.sample_per_category is not None and len(inputs) > args.sample_per_category:
        indices = np.linspace(0, len(inputs) - 1, args.sample_per_category, dtype=int)
        inputs = [inputs[index] for index in indices]
    models = {tag: load_model(category_dir / f"{tag}.bin", args.device) for tag in args.methods}
    results = {tag: [] for tag in args.methods}
    for model in models.values():
        for _ in range(3):
            model.predict(Image.new("RGB", (model.image_size, model.image_size)))
    for index, (image_id, path) in enumerate(inputs):
        offset = index % len(args.methods)
        order = args.methods[offset:] + args.methods[:offset]
        shared_rgb = load_rgb(path) if args.decoded_input else None
        for tag in order:
            sync()
            start = perf_counter()
            image = shared_rgb if shared_rgb is not None else load_rgb(path)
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
    parser.add_argument(
        "--methods", nargs="+", choices=(*DEFAULT_METHODS, "fused", "fine", "hybrid"), default=DEFAULT_METHODS
    )
    parser.add_argument("--decoded-input", action="store_true", help="Share decoded RGB per image for model-path timing")
    parser.add_argument("--sample-per-category", type=int, help="Take an evenly spaced subset of the fixed selection")
    args = parser.parse_args()
    if len(set(args.methods)) != len(args.methods):
        parser.error("--methods must list distinct methods")
    if args.sample_per_category is not None and args.sample_per_category < 1:
        parser.error("--sample-per-category must be positive")
    torch.set_num_threads(2)
    sync = torch.cuda.synchronize if args.device == "cuda" else lambda: None
    timing_start = "already decoded RGB" if args.decoded_input else "PNG decode"
    report = dict(device=args.device, gpu=torch.cuda.get_device_name() if args.device == "cuda" else None,
                  warmup=3, timing=timing_start + " through polygon generation; excludes result writes and warmup",
                  categories={})
    for category_dir in sorted(args.models.iterdir()):
        print(f"Measuring {category_dir.name}", flush=True)
        report["categories"][category_dir.name] = measure_category(args, category_dir, sync)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)


if __name__ == "__main__":
    main()
