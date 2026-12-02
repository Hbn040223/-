"""Run a frozen detector on the team's development split and score with the local evaluator."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np
from PIL import Image
import torch

from vit_ad import Detector


def score_category(detector, data, category, paths, evaluator, work):
    dataset, pred = work / "dataset", work / "pred"
    pred.mkdir()
    records, times = {}, []
    for i, rel in enumerate(paths):
        product, split, defect, filename = Path(rel).parts
        if product != category or split != "test":
            raise ValueError(f"Invalid development manifest entry: {rel}")
        image_path = (data / rel).resolve(strict=True)
        start = time.perf_counter()
        with Image.open(image_path) as image:
            score, field = detector.predict(image)
            wh = image.size
        times.append((time.perf_counter() - start) * 1000)
        if field.shape != (wh[1], wh[0]) or not np.isfinite(field).all() or not np.isfinite(score):
            raise ValueError(f"Invalid prediction: {rel}")
        map_name = f"{i}.npy"
        np.save(pred / map_name, field, allow_pickle=False)
        key = Path("test") / defect / filename
        records[key.as_posix()] = dict(anomaly_score=score, anomaly_map=map_name)
        link = dataset / key
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(image_path)
        if defect != "good":
            source = (data / product / "ground_truth" / defect / filename).resolve(strict=True)
            with Image.open(source) as mask:
                if mask.size != wh or not mask.convert("L").getbbox():
                    raise ValueError(f"Invalid mask: {source}")
            mask_link = dataset / "ground_truth" / defect / (Path(filename).stem + "_mask.png")
            mask_link.parent.mkdir(parents=True, exist_ok=True)
            mask_link.symlink_to(source)
    (pred / "pred.json").write_text(json.dumps(records))
    command = [sys.executable, str(evaluator), "--data-path", str(dataset), "--pred-path", str(pred),
               "--device", "cpu", "--resize-long", "512", "--out", str(work / "official.json")]
    subprocess.run(command, check=True, env=dict(os.environ, OFFLINE_EVAL_PLAIN="1"))
    result = json.loads((work / "official.json").read_text())
    if not all(result["meta"][key] == len(paths) for key in ("n_matched", "n_total_dataset", "n_total_pred")):
        raise ValueError("Incomplete official evaluation")
    if not all(np.isfinite(v) for v in result["result"].values()):
        raise ValueError("Non-finite official score")
    result["local_ms_decode_through_original_map"] = dict(
        median=float(np.median(times)), p95=float(np.percentile(times, 95)), max=max(times))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--manifest", type=Path, default=Path(__file__).with_name("development.json"))
    p.add_argument("--official", type=Path, default=Path(__file__).resolve().parents[2] / "赛事资料" / "官方离线评测脚本" / "eval_offline.py")
    p.add_argument("--category", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = p.parse_args()
    if args.out.exists():
        p.error("Choose a new result path")
    torch.set_num_threads(4)
    paths = [s for s in json.loads(args.manifest.read_text()) if Path(s).parts[0] == args.category]
    if not paths or len(paths) != len(set(paths)):
        p.error("Category missing or duplicate paths in manifest")
    detector = Detector(args.model, args.device)
    with TemporaryDirectory(prefix="omni_vit_dev_") as folder:
        result = score_category(detector, args.data, args.category, paths, args.official, Path(folder))
    result.update(category=args.category, inference_device=args.device)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
