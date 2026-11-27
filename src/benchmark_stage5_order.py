"""Repeat the four CPU-selected candidates on GPU in forward and reverse order."""

import argparse
import json
from pathlib import Path

import torch
import predict
import train
from measure_stage4_gpu import run_cli


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("models", "inputs-run", "data-root", "weights", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    summary = {"device": torch.cuda.get_device_name(), "warmup": 2, "categories": {}}
    for category in ("infusion_bottle_bottom5", "capacitor1"):
        models = {mode: args.models / category / mode / "model/output.bin"
                  for mode in ("layer2", "layer1_layer2", "layer1_layer2_deep_score")}
        large = args.out / category / "single_384/model"
        torch.cuda.empty_cache()
        run_cli(train, ["--train-dir", args.data_root / category / "train/good", "--device", "cuda",
                        "--weights", args.weights, "--image-size", 384, "--out", large])
        models["single_384"] = large / "output.bin"
        inputs = args.inputs_run / category / "inputs"
        expected = {p.name for p in inputs.glob("*.png")}
        for path in inputs.glob("*.png"):
            path.read_bytes()
        results = {}
        for order, sequence in (("forward", list(models)), ("reverse", list(reversed(models)))):
            for name in sequence:
                pred = args.out / category / order / name
                torch.cuda.empty_cache()
                run_cli(predict, ["--model", models[name], "--images", inputs, "--device", "cuda",
                                  "--warmup", 2, "--out", pred])
                speed = json.loads((pred / "inference.json").read_text())
                images = speed["images"]
                if {r["image"] for r in images} != expected or not speed["state_unchanged"]:
                    raise ValueError(f"Incomplete or state-changing predictions: {pred}")
                metrics = dict(n=len(images), mean_ms=speed["mean_ms"], p95_ms=speed["p95_ms"],
                               over_100_ms=sum(r["milliseconds"] > 100 for r in images),
                               predict_peak_mib=max(r["cuda_peak_allocated_mb"] for r in images))
                results.setdefault(name, {})[order] = metrics
        summary["categories"][category] = results
    (args.out / "timings.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
