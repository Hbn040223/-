"""Evaluate baseline image scores paired with existing fusion localization maps."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "fusion", "official-dir", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    config = json.loads((args.fusion / "config.json").read_text(encoding="utf-8"))
    for cat in config["categories"]:
        single = args.baseline / cat / "evaluation"
        fusion = args.fusion / cat / "evaluation"
        target = args.out / cat
        combined = target / "pred"
        baseline = json.loads((single / "pred/pred.json").read_text())
        maps = json.loads((fusion / "pred/pred.json").read_text())
        if baseline.keys() != maps.keys():
            raise ValueError(f"Unpaired predictions for {cat}")
        predictions = {}
        for key, item in maps.items():
            path = (fusion / "pred" / item["anomaly_map"]).resolve(strict=True)
            predictions[key] = {"anomaly_score": baseline[key]["anomaly_score"],
                                "anomaly_map": Path(os.path.relpath(path, combined)).as_posix()}
        combined.mkdir(parents=True, exist_ok=False)
        (combined / "pred.json").write_text(json.dumps(predictions), encoding="utf-8")
        result_file = target / "result.json"
        with (target / "evaluation.log").open("w", encoding="utf-8") as log:
            subprocess.run([sys.executable, str(args.official_dir / "eval_offline.py"),
                            "--data-path", str(fusion / "dataset"), "--pred-path", str(combined),
                            "--resize-long", "512", "--device", "cpu", "--out", str(result_file)],
                           check=True, stdout=log, stderr=subprocess.STDOUT,
                           env=dict(os.environ, PYTHONIOENCODING="utf-8", OFFLINE_EVAL_PLAIN="1",
                                    OMP_NUM_THREADS="2", MKL_NUM_THREADS="2"))
        merged = json.loads(result_file.read_text())
        if merged["meta"]["n_matched"] != len(maps):
            raise ValueError(f"Missing official matches for {cat}")
        for folder, prefix in ((single, "image_"), (fusion, "pixel_")):
            expected = json.loads((folder / "result.json").read_text())["result"]
            for k, v in expected.items():
                if k.startswith(prefix) and abs(merged["result"][k] - v) > 1e-10:
                    raise ValueError(f"Metric mismatch for {cat}: {k}")


if __name__ == "__main__":
    main()
