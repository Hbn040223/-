"""Test the four integrated checkpoints through the platform adapter and score the full holdout."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import shutil
from statistics import mean
import subprocess
import sys

import numpy as np
import torch

from baseline import NormalFeatureModel, TiledPatchCoreNormalFeatureModel, TiledPatchCoreWithStatisticalImageScore
from compare_patchcore import read
from evaluate_tiled_full_development import COMBINATION, METRICS, find_case, predict_and_score, write
from omni_ad import load_rgb, training_images
from predict import display_polygons
from validate_tiled_holdout import SELECTED, load_validated_model


def run(script, *args):
    subprocess.run([sys.executable, str(Path(__file__).with_name(script)), *map(str, args)], check=True)


def verify_selected(args, category, rows, normal, baseline, baseline_hash):
    folder = args.out / category
    prior = args.reference["categories"][category]
    tiled, tiled_hash = load_validated_model(find_case(args.tiles, category), normal, TiledPatchCoreNormalFeatureModel)
    if prior["checkpoint_sha256"] != {"baseline": baseline_hash, "tiled_patchcore": tiled_hash}:
        raise ValueError(f"Reference checkpoint changed for {category}")
    model_dir = folder / "model"
    if not model_dir.exists():
        run("train.py", "--train-dir", normal[0].parent, "--weights", args.weights, "--out", model_dir,
            "--feature-mode", TiledPatchCoreWithStatisticalImageScore.feature_mode)
    _, model_hash = load_validated_model(folder, normal, TiledPatchCoreWithStatisticalImageScore)
    mount = folder / "input"
    images = mount / "imgs"
    images.mkdir(parents=True)
    (mount / "model").mkdir()
    shutil.copyfile(model_dir / "output.bin", mount / "model/output.bin")
    for row in rows:
        shutil.copyfile(args.data_root / row["image"], images / (row["id"] + ".png"))
    write(mount / "param.json", {"algorithmType": 103, "platType": 1, "imagePath": "/imgs", "modelPath": "/model/output.bin"})
    write(folder / "selection.json", rows)
    run("platform_entry.py", "predict", "--input", mount, "--output", folder / "output")
    predictions = read(mount / "pred/pred.json")
    for row in rows:
        name = row["id"]
        image = load_rgb(images / (name + ".png"))
        score, _ = baseline.predict(image)
        _, amap = tiled.predict(image)
        entry = predictions[f"test/{name}.png"]
        stored = np.load(mount / "pred" / entry["anomaly_map"], allow_pickle=False)
        polygons = read(folder / "output" / (name + ".json"))
        if (entry["anomaly_score"] != score or not np.array_equal(stored, amap)
                or polygons != display_polygons(image, score, amap, 0.5, name)):
            raise ValueError(f"Integrated prediction differs from reference for {category}/{name}")
    run("evaluate_offline.py", "--data-root", args.data_root, "--manifest", folder / "selection.json",
        "--pred", mount / "pred", "--official-dir", args.official_dir, "--out", folder / "evaluation")
    actual = read(folder / "evaluation/result.json")["result"]
    if any(not math.isclose(actual[k], prior[COMBINATION][k], abs_tol=1e-10) for k in METRICS):
        raise ValueError(f"Integrated metrics differ from the recorded replay for {category}")
    return {"baseline": prior["baseline"], "candidate": actual, "verified_images": len(rows),
            "candidate_sha256": model_hash}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data-root", "split", "official-dir", "weights", "reference", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    for key in ("baseline", "tiles"):
        parser.add_argument("--" + key, type=Path, nargs="+", required=True)
    args = parser.parse_args()
    args.reference = read(args.reference)
    split_hash = sha256(args.split.read_bytes()).hexdigest()
    if split_hash != args.reference["split_sha256"]:
        raise ValueError("Different split from the original holdout experiment")
    sys.path.insert(0, str(args.official_dir.resolve()))
    import eval_offline
    import metrics

    torch.set_num_threads(2)
    groups = defaultdict(list)
    for row in read(args.split)["holdout"]:
        groups[row["category"]].append({**row, "id": sha256(row["image"].encode()).hexdigest()[:20]})
    if len(groups) != 29 or sum(map(len, groups.values())) != 448:
        raise ValueError("Incomplete holdout")
    results = {}
    args.out.mkdir(parents=True, exist_ok=True)
    for category in (*SELECTED, *sorted(groups.keys() - set(SELECTED))):
        rows = groups[category]
        normal = training_images(args.data_root, category)
        source = find_case(args.baseline, category)
        if source is None:
            raise FileNotFoundError(f"No baseline for {category}")
        baseline, checkpoint_hash = load_validated_model(source, normal, NormalFeatureModel)
        if category in SELECTED:
            record = verify_selected(args, category, rows, normal, baseline, checkpoint_hash)
        else:
            actual = predict_and_score(baseline, rows, args.data_root, eval_offline, metrics.precision_recall_curve)
            record = {"baseline": actual, "candidate": actual}
        results[category] = {"images": len(rows), "baseline_sha256": checkpoint_hash, **record}
        print(f"{category}: {len(rows)} images, pixel AP {record['candidate']['pixel_ap']:.4f}", flush=True)
    macro = {arm: {k: mean(row[arm][k] for row in results.values()) for k in METRICS}
             for arm in ("baseline", "candidate")}
    write(args.out / "summary.json", {"split_sha256": split_hash, "device": "cpu", "resize_long": 512,
                                      "images": 448, "categories": results, "macro": macro})
    print(json.dumps(macro, indent=2))


if __name__ == "__main__":
    main()
