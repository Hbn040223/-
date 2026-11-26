"""Adapt selected Omni-AD images to the original official offline evaluator."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
from PIL import Image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--pred", type=Path, required=True)
    parser.add_argument("--official-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    predictions = json.loads((args.pred / "pred.json").read_text(encoding="utf-8"))
    if set(predictions) != {f"test/{row['id']}.png" for row in manifest}:
        raise ValueError("Manifest and predictions must match exactly")
    args.out.mkdir(parents=True, exist_ok=False)
    offline_predictions = {}
    for row in manifest:
        name = f"test/{'anomaly' if row['label'] else 'good'}/{row['id']}.png"
        target = args.out / "dataset" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(args.data_root / row["image"], target)
        if row["label"]:
            mask = args.data_root / row["mask"]
            if not mask.is_file():
                raise FileNotFoundError(mask)
            with Image.open(mask) as annotation, Image.open(target) as image:
                if annotation.size != image.size or not annotation.convert("L").getbbox():
                    raise ValueError(f"Invalid or misaligned mask for {row['image']}")
            target_mask = args.out / "dataset" / "ground_truth" / "anomaly" / f"{row['id']}_mask.png"
            target_mask.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(mask, target_mask)
        original = predictions[f"test/{row['id']}.png"]
        map_path = args.pred / original["anomaly_map"]
        if not map_path.is_file():
            raise FileNotFoundError(map_path)
        offline_predictions[name] = {"anomaly_score": original["anomaly_score"],
                                     "anomaly_map": Path(os.path.relpath(map_path, args.out / "pred")).as_posix()}
    (args.out / "pred").mkdir()
    (args.out / "pred" / "pred.json").write_text(json.dumps(offline_predictions, indent=2), encoding="utf-8")
    command = [sys.executable, str(args.official_dir / "eval_offline.py"),
               "--data-path", str(args.out / "dataset"), "--pred-path", str(args.out / "pred"),
               "--resize-long", "512", "--device", "cpu", "--out", str(args.out / "result.json")]
    environment = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1", OFFLINE_EVAL_PLAIN="1")
    with (args.out / "evaluation.log").open("w", encoding="utf-8") as log:
        subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT, env=environment)
    result = json.loads((args.out / "result.json").read_text(encoding="utf-8"))
    if result["meta"]["n_matched"] != len(manifest):
        raise ValueError("Official evaluator skipped selected images")
    if not all(np.isfinite(value) for value in result["result"].values()):
        raise ValueError("Official evaluator returned non-finite metrics")
    print(json.dumps(result["result"], indent=2))


if __name__ == "__main__":
    main()
