"""Fit normal feature statistics and save output.bin using only a normal image directory."""

import argparse
from datetime import timedelta
import json
from pathlib import Path
import time
from types import SimpleNamespace

import psutil
import torch

from baseline import MODEL_TYPES, NormalFeatureModel, WEIGHT_SHA256, load_pretrained
from omni_ad import load_rgb


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-dir", type=Path, required=True)
    parser.add_argument("--backbone", choices=("resnet18", "dinov2_vits14"), default="resnet18")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--feature-mode", choices=MODEL_TYPES, default=NormalFeatureModel.feature_mode)
    parser.add_argument("--limit", type=int, default=0, help="0 uses all normal images")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("limit must be nonnegative")
    torch.manual_seed(0)
    torch.set_num_threads(2)
    if args.backbone == "dinov2_vits14":
        from vit_ad import LONG_EDGE, fit
        if args.image_size != LONG_EDGE or args.limit:
            parser.error("DINOv2 Exp-0 requires image size 256 and the complete normal sample set")
        folders = sorted(args.train_dir.glob("*/train/good"))
        flat = sorted(args.train_dir.glob("*.png"))
        if folders and flat:
            parser.error("Training data mixes flat PNGs and product directories")
        if not folders and len(flat) < 2:
            parser.error("Provide at least two flat normal PNGs, or product train/good directories")
        if args.out.exists() and any(args.out.iterdir()):
            raise FileExistsError(f"Training output directory must be empty: {args.out}")
        args.out.mkdir(parents=True, exist_ok=True)
        start = time.perf_counter()
        with (args.out / "state.txt").open("w", encoding="utf-8", buffering=1) as state:
            state.write("Start DINOv2 normal prototype fitting\n")

            def report_iteration(step, total, iteration_time, remaining, loss):
                peak = torch.cuda.max_memory_allocated() / 2**20 if args.device == "cuda" else 0
                eta = timedelta(seconds=round(remaining))
                state.write(f"Epoch(train) [{step}][1/1] Iter: {step}/{total} eta:{eta} "
                            f"time:{iteration_time:.6f} memory:{peak:.3f} loss:{loss:.6f}\n")

            report = fit(SimpleNamespace(
                backbone="dinov2_small", data=args.train_dir, folders=folders or [args.train_dir],
                weights=args.weights, model=args.out / "output.bin", device=args.device,
            ), report_iteration=report_iteration)
            report["training_seconds_including_io_load_and_save"] = time.perf_counter() - start
            report["loss"] = "mean cosine distance to assigned prototypes before each centroid update"
            (args.out / "training.json").write_text(json.dumps(report), encoding="utf-8")
            state.write("finish normal prototype fitting\n")
        return
    images = sorted(args.train_dir.glob("*.png"))
    if args.limit:
        images = images[:args.limit]
    if len(images) < 2:
        raise ValueError("Provide at least two normal images")
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError(f"Training output directory must be empty: {args.out}")
    args.out.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    model = MODEL_TYPES[args.feature_mode](args.image_size)
    load_pretrained(model, args.weights)
    model.to(args.device)
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    with (args.out / "state.txt").open("w", encoding="utf-8") as log:
        residual = model.fit(load_rgb(path) for path in images)
        if args.device == "cuda":
            torch.cuda.synchronize()
        gpu_peak = torch.cuda.max_memory_allocated() / 2**20 if args.device == "cuda" else None
        gpu_reserved = torch.cuda.max_memory_reserved() / 2**20 if args.device == "cuda" else None
        torch.save({"format_version": 1, "image_size": args.image_size, "feature_mode": model.feature_mode,
                    "state_dict": model.cpu().state_dict()}, args.out / "output.bin")
        elapsed = time.perf_counter() - start
        log.write(f"Epoch(train) [1][1/1] Iter: 1/1 eta:0:00:00 time:{elapsed:.6f} memory:{gpu_peak or 0:.3f} loss:{residual:.6f} normal_images:{len(images)}\n")
        log.write("finish normal feature statistics fitting\n")
    metadata = {"method": model.method, "feature_mode": model.feature_mode,
                "normal_images": [str(path) for path in images], "weights_sha256": WEIGHT_SHA256,
                "image_size": args.image_size, "device": args.device,
                "training_seconds_including_io_load_and_save": elapsed,
                "cuda_peak_allocated_mb": gpu_peak,
                "cuda_peak_reserved_mb": gpu_reserved,
                "observed_process_rss_mb": psutil.Process().memory_info().rss / 2**20,
                "note": "Statistical fitting has no optimizer; the log loss field records mean normal feature residual."}
    (args.out / "training.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Fitted {len(images)} normal images in {elapsed:.3f}s: {args.out / 'output.bin'}")


if __name__ == "__main__":
    main()
