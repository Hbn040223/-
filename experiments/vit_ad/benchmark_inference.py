"""Measure the full per-image path including the platform polygon postprocessing."""
import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image
import torch
from vit_ad import Detector


def polygons(field, threshold):
    contours, _ = cv2.findContours((field >= threshold).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    result = []
    for c in contours:
        points = cv2.approxPolyDP(c, 1.0, True).reshape(-1, 2)
        if len(points) >= 3:
            result.append({"category_Name": "1", "id": len(result) + 1, "type": "polygon",
                           "segmentation": [points.reshape(-1).tolist()]})
    return result


def display_threshold(model, data):
    # Balanced deterministic reference from normal training samples only.
    sampled = []
    rng = np.random.default_rng(42)
    for folder in sorted(data.glob("*/train/good")):
        files = sorted(folder.glob("*.png"))
        for index in rng.choice(len(files), min(3, len(files)), replace=False):
            with Image.open(files[index]) as image:
                _, field = model.predict(image)
            sampled.append(field[::max(1, field.shape[0] // 64), ::max(1, field.shape[1] // 64)].ravel())
    return float(np.quantile(np.concatenate(sampled), .99))


def stats(ms):
    return dict(mean=float(np.mean(ms)), median=float(np.median(ms)), p95=float(np.percentile(ms, 95)),
                max=max(ms), over_100=sum(v > 100 for v in ms), count=len(ms))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--manifest", type=Path, default=Path(__file__).with_name("development.json"))
    p.add_argument("--threshold", type=float, help="Display contour threshold; has no effect on anomaly maps or AP")
    args = p.parse_args()
    if args.out.exists():
        p.error("Choose a new output file")
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    names = json.loads(args.manifest.read_text())
    model = Detector(args.model, "cuda")
    threshold = args.threshold if args.threshold is not None else display_threshold(model, args.data)
    for _ in range(3):
        model.predict(Image.new("RGB", (256, 256)))
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    records = []
    for name in names:
        start = time.perf_counter()
        with Image.open(args.data / name) as file:
            image = file.convert("RGB")
        decoded = time.perf_counter()
        score, field = model.predict(image)
        host_ready = time.perf_counter()
        if not np.isfinite(field).all() or not (0 <= score <= 1 and field.min() >= 0 and field.max() <= 1):
            raise ValueError(f"Invalid map or image score: {name}")
        regions = polygons(field, threshold)
        torch.cuda.synchronize()
        done = time.perf_counter()
        records.append(dict(image=name, ms=(done-start)*1000, decode_ms=(decoded-start)*1000,
                            model_and_map_ms=(host_ready-decoded)*1000, post_ms=(done-host_ready)*1000,
                            anomaly_score=score, polygons=len(regions)))
    latency = stats([r["ms"] for r in records])
    report = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, threshold=threshold, threshold_source=("manual" if args.threshold is not None else "99th percentile from sampled train/good pixels"),
                  input="batch=1, all development images in fixed manifest order, 3 synthetic warmups",
                  timing="includes PNG decode, RGB preprocessing, encoder, anomaly scores, original map restoration, GPU-to-CPU copy, validation, polygon generation; excludes model load, JSON serialization and file writes",
                  peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,
                  peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20,
                  latency_ms=latency, nonempty_contours=sum(r["polygons"] > 0 for r in records), images=records)
    with args.out.open("x") as f:
        json.dump(report, f, ensure_ascii=False, allow_nan=False)
    print(json.dumps({k: v for k, v in report.items() if k != "images"}))


if __name__ == "__main__":
    main()
