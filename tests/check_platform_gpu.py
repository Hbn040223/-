"""Run the platform JSON/mount contract on an actual CUDA device."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("This integration check requires a real CUDA device")
    source = args.run / "dumplings2"
    args.out.mkdir(parents=True, exist_ok=False)
    inputs = args.out / "input"
    (inputs / "model").mkdir(parents=True)
    shutil.copy2(source / "model/output.bin", inputs / "model/output.bin")
    shutil.copytree(source / "inputs", inputs / "imgs")
    param = {"algorithmType": 103, "algorithmSubType": 0, "modelType": 4,
             "modelPath": "/model/output.bin", "imagePath": "/imgs", "platType": 2,
             "cnnParam": {"MinScore": "0.50"}}
    (inputs / "param.json").write_text(json.dumps(param), encoding="utf-8")
    entry = Path(__file__).resolve().parents[1] / "src/platform_entry.py"
    subprocess.run([sys.executable, str(entry), "predict", "--input", str(inputs),
                    "--output", str(args.out / "output")], check=True)
    original = json.loads((source / "pred/pred.json").read_text())
    predicted = json.loads((inputs / "pred/pred.json").read_text())
    if original.keys() != predicted.keys():
        raise AssertionError("Platform inference did not return all selected images")
    for name in original:
        reference = original[name]
        result = predicted[name]
        np.testing.assert_allclose(reference["anomaly_score"], result["anomaly_score"], rtol=1e-6, atol=1e-6)
        expected_map = np.load(source / "pred" / reference["anomaly_map"], allow_pickle=False)
        actual_map = np.load(inputs / "pred" / result["anomaly_map"], allow_pickle=False)
        np.testing.assert_allclose(expected_map, actual_map, rtol=1e-6, atol=1e-6)
    performance = json.loads((inputs / "pred/inference.json").read_text())
    if performance["device"] != "cuda" or not performance["state_unchanged"]:
        raise AssertionError("Expected frozen GPU inference")
    report = {"cuda": True, "matched_images": len(predicted), "predictions_match_cli": True,
              "state_unchanged": True, "performance": performance}
    (args.out / "check_result.json").write_text(json.dumps(report, indent=2))
    print(f"Actual CUDA platform entry passed for {len(predicted)} images")


if __name__ == "__main__":
    main()
