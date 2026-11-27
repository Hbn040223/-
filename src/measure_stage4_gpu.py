"""Measure the single-layer baseline on one CUDA device for every development category."""

import argparse
from collections import defaultdict
import errno
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

import numpy as np
import torch
import predict
import train


def run_cli(module, arguments):
    previous = sys.argv
    try:
        sys.argv = [module.__file__, *map(str, arguments)]
        module.main()
    finally:
        sys.argv = previous


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--image-size", type=int, default=256)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("A CUDA device is required for GPU measurements")
    split_bytes = args.split.read_bytes()
    groups = defaultdict(dict)
    for row in json.loads(split_bytes)["development"]:
        source = args.data_root / row["image"]
        if not source.is_file():
            raise FileNotFoundError(source)
        name = hashlib.sha256(row["image"].encode()).hexdigest()[:20] + ".png"
        if name in groups[row["category"]]:
            raise ValueError(f"Duplicate development image: {source}")
        groups[row["category"]][name] = source
    results = []
    timings = []
    card = torch.cuda.get_device_properties(0)
    args.out.mkdir(parents=True, exist_ok=False)
    for category, images in sorted(groups.items()):
        case = args.out / category
        inputs = case / "inputs"
        inputs.mkdir(parents=True)
        for name, source in images.items():
            try:
                os.link(source, inputs / name)
            except OSError as exc:
                if exc.errno != errno.EXDEV:
                    raise
                shutil.copyfile(source, inputs / name)
        torch.cuda.empty_cache()
        run_cli(train, ["--train-dir", args.data_root / category / "train/good", "--weights", args.weights,
                        "--device", "cuda", "--image-size", args.image_size, "--out", case / "model"])
        torch.cuda.empty_cache()
        run_cli(predict, ["--model", case / "model/output.bin", "--images", inputs, "--device", "cuda",
                          "--out", case / "pred"])
        training = json.loads((case / "model/training.json").read_text(encoding="utf-8"))
        prediction = json.loads((case / "pred/inference.json").read_text(encoding="utf-8"))
        if ({r["image"] for r in prediction["images"]} != images.keys()
                or len(prediction["images"]) != len(images) or not prediction["state_unchanged"]):
            raise ValueError(f"Incomplete or state-changing inference for {category}")
        timings.extend(row["milliseconds"] for row in prediction["images"])
        results.append({
            "category": category, "n_train": len(training["normal_images"]), "n_development": len(images),
            "train_peak_allocated_mib": training["cuda_peak_allocated_mb"],
            "train_peak_reserved_mib": training["cuda_peak_reserved_mb"],
            "infer_peak_allocated_mib": max(row["cuda_peak_allocated_mb"] for row in prediction["images"]),
            "infer_peak_reserved_mib": max(row["cuda_peak_reserved_mb"] for row in prediction["images"]),
            "train_seconds": training["training_seconds_including_io_load_and_save"],
            "infer_mean_ms": prediction["mean_ms"], "infer_p95_ms": prediction["p95_ms"],
        })
        print(f"Measured {category} ({len(results)}/{len(groups)})", flush=True)
    output = {"card": card.name, "card_mib": card.total_memory / 2**20, "torch": str(torch.__version__),
              "cuda": torch.version.cuda, "physical_gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
              "split_sha256": hashlib.sha256(split_bytes).hexdigest(),
              "weights_sha256": hashlib.sha256(args.weights.read_bytes()).hexdigest(), "categories": results,
              "image_size": args.image_size, "mean_ms": float(np.mean(timings)),
              "p95_ms": float(np.percentile(timings, 95)), "over_100_ms": sum(t > 100 for t in timings)}
    (args.out / "resources.json").write_text(json.dumps(output, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
