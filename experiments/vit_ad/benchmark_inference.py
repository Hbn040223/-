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
    if field.dtype == np.float32 and field.size >= 8_000_000:
        mask = cv2.compare(field, float(np.float32(threshold)), cv2.CMP_GE)
    else:
        mask = (field >= threshold).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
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


def validated_polygons(score, field, threshold, name):
    if field.dtype == np.float32 and field.size >= 8_000_000:
        upper = float(np.nextafter(np.float32(1), np.float32(np.inf)))
        valid, _ = cv2.checkRange(field, quiet=True, minVal=0, maxVal=upper)
    else:
        valid = np.isfinite(field).all() and field.min() >= 0 and field.max() <= 1
    if not valid or not 0 <= score <= 1:
        raise ValueError(f"Invalid map or image score: {name}")
    return polygons(field, threshold)


def measure_image(model, path, threshold, *, profile_stages):
    torch.cuda.synchronize()
    start = time.perf_counter()
    with Image.open(path) as source:
        image = source.convert("RGB")
    decoded = time.perf_counter()
    marks = {}
    previous = decoded

    def phase_end(name):
        nonlocal previous
        torch.cuda.synchronize()
        now = time.perf_counter()
        marks[name] = (now - previous) * 1000
        previous = now

    score, field = model.predict(image, phase_end=phase_end if profile_stages else None)
    host_ready = time.perf_counter()
    regions = validated_polygons(score, field, threshold, path)
    torch.cuda.synchronize()
    done = time.perf_counter()
    record = dict(
        total_with_decode_ms=(done - start) * 1000,
        total_from_rgb_ms=(done - decoded) * 1000,
        decode_ms=(decoded - start) * 1000,
        model_and_map_ms=(host_ready - decoded) * 1000,
        post_ms=(done - host_ready) * 1000,
        anomaly_score=score,
        polygons=len(regions),
    )
    record["ms"] = record["total_with_decode_ms"]
    if profile_stages:
        record.update(dict(
            preprocess_ms=marks["preprocess_ms"],
            forward_and_score_ms=marks["forward_and_score_ms"],
            restore_and_copy_ms=marks["restore_and_copy_ms"],
            validate_and_contours_ms=(done - host_ready) * 1000,
        ))
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--manifest", type=Path, default=Path(__file__).with_name("development.json"))
    p.add_argument("--threshold", type=float, help="Display contour threshold; has no effect on anomaly maps or AP")
    p.add_argument("--fp16", action="store_true", help="Use CUDA FP16 autocast and keep float32 output maps")
    p.add_argument("--profile-stages", action="store_true", help="Run a separate synchronized replay for stage timings")
    args = p.parse_args()
    if args.out.exists():
        p.error("Choose a new output file")
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    names = json.loads(args.manifest.read_text())
    model = Detector(args.model, "cuda", fp16=args.fp16)
    threshold = args.threshold if args.threshold is not None else display_threshold(model, args.data)
    for _ in range(3):
        model.predict(Image.new("RGB", (256, 256)))
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    records = [dict(image=name, **measure_image(model, args.data / name, threshold, profile_stages=False))
               for name in names]
    peak_allocated = torch.cuda.max_memory_allocated() / 2**20
    peak_reserved = torch.cuda.max_memory_reserved() / 2**20
    if args.profile_stages:
        segments = ("preprocess_ms", "forward_and_score_ms", "restore_and_copy_ms", "validate_and_contours_ms")
        for name, record in zip(names, records):
            profiled = measure_image(model, args.data / name, threshold, profile_stages=True)
            record.update({segment: profiled[segment] for segment in segments})
    totals = ("total_with_decode_ms", "total_from_rgb_ms")
    report = dict(
        gpu=torch.cuda.get_device_name(), torch=torch.__version__, threshold=threshold,
        precision="fp16_autocast" if args.fp16 else "fp32",
        threshold_source="manual" if args.threshold is not None else "99th percentile from sampled train/good pixels",
        input="batch=1, development images in manifest order, 3 synthetic warmups",
        timing="complete path through polygon generation, excludes model load, warmup, JSON and writes",
        stage_timing="separate synchronized replay" if args.profile_stages else "disabled",
        peak_allocated_MiB=peak_allocated, peak_reserved_MiB=peak_reserved,
        latency_ms=stats([r["total_with_decode_ms"] for r in records]),
        latency_by_scope={key: stats([r[key] for r in records]) for key in totals},
        slowest_by_scope={key: sorted(records, key=lambda row: row[key], reverse=True)[:10] for key in totals},
        nonempty_contours=sum(r["polygons"] > 0 for r in records), images=records,
    )
    with args.out.open("x") as f:
        json.dump(report, f, ensure_ascii=False, allow_nan=False)
    print(json.dumps({k: v for k, v in report.items() if k != "images"}))


if __name__ == "__main__":
    main()
