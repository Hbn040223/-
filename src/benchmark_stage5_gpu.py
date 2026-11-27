"""Benchmark three score modes on the paired fourth-stage anonymous development inputs."""

import argparse
import json
from pathlib import Path

import torch
import predict
import train
from measure_stage4_gpu import run_cli


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data-root", "weights", "inputs-run", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    summary = {"device": torch.cuda.get_device_name(), "warmup": 2, "categories": {}}
    for category in ("infusion_bottle_bottom5", "capacitor1"):
        inputs = args.inputs_run / category / "inputs"
        expected = {p.name for p in inputs.glob("*.png")}
        results = {}
        for mode in ("layer2", "layer1_layer2", "layer1_layer2_deep_score"):
            case = args.out / category / mode
            torch.cuda.empty_cache()
            run_cli(train, ["--train-dir", args.data_root / category / "train/good", "--feature-mode", mode,
                            "--weights", args.weights, "--device", "cuda", "--out", case / "model"])
            torch.cuda.empty_cache()
            run_cli(predict, ["--model", case / "model/output.bin", "--images", inputs, "--device", "cuda",
                              "--warmup", 2, "--out", case / "pred"])
            speed = json.loads((case / "pred/inference.json").read_text())
            fit = json.loads((case / "model/training.json").read_text())
            images = speed["images"]
            if {im["image"] for im in images} != expected or not speed["state_unchanged"]:
                raise ValueError(f"Incomplete or state-changing predictions: {case}")
            results[mode] = dict(n=len(images), n_train=len(fit["normal_images"]), mean_ms=speed["mean_ms"],
                                 p95_ms=speed["p95_ms"], over_100_ms=sum(im["milliseconds"] > 100 for im in images),
                                 train_peak_mib=fit["cuda_peak_allocated_mb"],
                                 predict_peak_mib=max(im["cuda_peak_allocated_mb"] for im in images))
        summary["categories"][category] = results
    (args.out / "timings.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
