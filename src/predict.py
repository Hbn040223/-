"""Predict a directory of opaque image IDs. Ground-truth data is not an input."""

import argparse
import os
from contextlib import ExitStack
import json
from pathlib import Path
import time

import cv2
import numpy as np
import psutil
import torch

from baseline import load_model
from omni_ad import load_rgb, decode_team_png


def display_polygons(image, score, amap, threshold, name):
    if amap.shape != (image.height, image.width) or not np.isfinite(amap).all() or not 0 <= score <= 1 or amap.min() < 0 or amap.max() > 1:
        raise ValueError(f"Invalid output for {name}")
    contours, _ = cv2.findContours((amap >= threshold).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polygons = []
    for contour in contours:
        points = cv2.approxPolyDP(contour, 1.0, True).reshape(-1, 2)
        if len(points) >= 3:
            polygons.append({"category_Name": "1", "id": len(polygons) + 1,
                             "type": "polygon", "segmentation": [points.reshape(-1).tolist()]})
    return polygons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--display-out", type=Path, help="Optional platform /output directory for JSON and logs")
    parser.add_argument("--threshold", type=float, default=0.5, help="Visualization threshold only")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--warmup", type=int, default=0, help="Untimed dummy forward passes, recorded separately")
    parser.add_argument("--reuse-host-array", action="store_true", help="Avoid a duplicate float32 anomaly map on the CPU")
    parser.add_argument('--team-mode', choices=['exact', 'triton', 'pipeline'])
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1:
        parser.error("threshold must be within [0,1]")
    if args.warmup < 0:
        parser.error("warmup must be nonnegative")
    torch.set_num_threads(2)
    with ExitStack() as stack:
        if args.team_mode:
            from team_bundle import load_team
            model = load_team(args.model, args.device, args.team_mode, stack)
        else:
            model = load_model(args.model, args.device)
        run(args, model)


def run(args, model):
    model.copy_output = not args.reuse_host_array
    before = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    fast_png = args.team_mode and os.getenv('QZB_FAST_PNG') == '1'
    paths = sorted(args.images.glob("*.png"))
    if not paths:
        raise ValueError("No input PNG images")
    warmup_start = time.perf_counter()
    if args.warmup:
        from PIL import Image
        dummy = Image.new("RGB", (model.image_size, model.image_size))
        for _ in range(args.warmup):
            model.predict(dummy)
        if args.device == "cuda":
            torch.cuda.synchronize()
    warmup_seconds = time.perf_counter() - warmup_start
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError(f"Prediction output directory must be empty: {args.out}")
    args.out.mkdir(parents=True, exist_ok=True)
    maps = args.out / "pred_maps" / "test"
    display = args.display_out or args.out / "display"
    maps.mkdir(parents=True)
    display.mkdir(parents=True, exist_ok=True)
    predictions, times = {}, []
    log_path = (args.display_out or args.out) / "reasoning.log"
    with log_path.open("w", encoding="utf-8") as log:
        log.write("reasoning start\n")
        try:
            for index, path in enumerate(paths, 1):
                if args.device == "cuda":
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter()
                image = decode_team_png(path.read_bytes()) if fast_png else load_rgb(path)
                decoded = time.perf_counter()
                score, amap = model.predict(image)
                polygons = display_polygons(image, score, amap, args.threshold, path.name)
                if args.device == "cuda":
                    torch.cuda.synchronize()
                elapsed = (time.perf_counter() - start) * 1000
                times.append({"image": path.name, "decode_ms": (decoded-start)*1000, "milliseconds": elapsed,
                              "cuda_peak_allocated_mb": torch.cuda.max_memory_allocated() / 2**20 if args.device == "cuda" else None,
                              "cuda_peak_reserved_mb": torch.cuda.max_memory_reserved() / 2**20 if args.device == "cuda" else None})
                np.save(maps / f"{path.stem}.npy", amap, allow_pickle=False)
                predictions[f"test/{path.name}"] = {"anomaly_score": score, "anomaly_map": f"pred_maps/test/{path.stem}.npy"}
                (display / f"{path.stem}.json").write_text(json.dumps(polygons), encoding="utf-8")
                log.write(f"reasoning imageName={path.name},sequence={index},algRunTime={elapsed:.6f},sdkRunTime={elapsed:.6f}\n")
                log.flush()
            frozen = all(torch.equal(value.detach().cpu(), before[key]) for key, value in model.state_dict().items())
            if not frozen:
                raise RuntimeError("Model state changed during inference")
            (args.out / "pred.json").write_text(json.dumps(predictions, indent=2), encoding="utf-8")
            metadata = {"fast_png": bool(fast_png), "team_mode": args.team_mode, "device": args.device, "state_unchanged": frozen, "images": times,
                        "mean_ms": float(np.mean([row["milliseconds"] for row in times])),
                        "p95_ms": float(np.percentile([row["milliseconds"] for row in times], 95)),
                        "observed_process_rss_mb": psutil.Process().memory_info().rss / 2**20,
                        "timing": "includes decode/preprocess/model/restore/contours, excludes model load, recorded warmup and result file writes",
                        "warmup_iterations": args.warmup, "warmup_seconds": warmup_seconds,
                        "visualization_threshold": args.threshold, "reuse_host_array": args.reuse_host_array}
            (args.out / "inference.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
            log.write("reasoning close success\n")
        except Exception as exc:
            log.write(f"reasoning error, code=0x80100000, message={exc}\n")
            raise
    print(f"Predicted {len(paths)} images, mean {metadata['mean_ms']:.1f}ms, frozen={frozen}")


if __name__ == "__main__":
    main()
