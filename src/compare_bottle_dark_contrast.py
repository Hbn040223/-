"""Test the frozen dark-line contrast rule on infusion bottle bottoms, using product-specific normal calibration."""

import argparse
from hashlib import sha256
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
import torch

from baseline import TiledPatchCoreWithStatisticalImageScore, line_contrast, weight_heat
from calibrate_ceramic_positions import evaluate
from compare_patchcore import read
from evaluate_tiled_full_development import development_cases, pr_metrics, write
from omni_ad import load_rgb, training_images
from validate_tiled_holdout import load_validated_model


CATEGORY = "infusion_bottle_bottom5"


def evaluate_split(args, rows, source, pred, model, adjust_heat, method, target, evaluator, curve):
    if rows != read(source / "selection.json"):
        raise ValueError("Frozen input manifest differs from the requested split")
    old = read(pred / "pred.json")
    target.mkdir()
    trial = {}
    for row in rows:
        name = f"test/{row['id']}.png"
        image = load_rgb(args.data_root / row["image"])
        score, base = model.predict(image)
        if not np.array_equal(base, np.load(pred / old[name]["anomaly_map"], mmap_mode="r")):
            raise ValueError(f"Frozen tiled map differs for {name}")
        if target.name == "holdout" and score != old[name]["anomaly_score"]:
            raise ValueError(f"Frozen image score differs for {name}")
        heat = adjust_heat(image, base)
        path = row["id"] + ".npy"
        np.save(target / path, heat, allow_pickle=False)
        trial[name] = {"anomaly_score": score, "anomaly_map": path}
    write(target / "pred.json", trial)
    results = {}
    for name, folder in (("tiled", pred), (method, target)):
        record = evaluate(args, None, rows, folder, evaluator, curve, False)
        results[name] = {k.replace("crack", "defect"): v for k, v in record.items()}
    reference = read(source / "evaluation/result.json")["result"]
    subprocess.run([sys.executable, str(Path(__file__).with_name("evaluate_offline.py")),
                    "--official-dir", str(args.official_dir), "--data-root", str(args.data_root),
                    "--manifest", str(source / "selection.json"), "--pred", str(target),
                    "--out", str(target / "official")], check=True)
    official = read(target / "official/result.json")["result"]
    for name, expected in (("tiled", reference), (method, official)):
        if any(abs(results[name][k] - expected[k]) > 1e-10 for k in ("pixel_ap", "pixel_f1")):
            raise ValueError(f"Official pixel metric mismatch for {name}")
    print(target.name, {name: x["pixel_ap"] for name, x in results.items()}, flush=True)
    results["official_" + method] = official
    return results


def holdout_sensitivity(args, rows, pred, trial, evaluator, curve, method="dark"):
    """Keep all normal images; omit one anomalous image at a time from both arms."""
    masks, scores = [], {"tiled": [], method: []}
    indexes = {name: read(folder / "pred.json") for name, folder in (("tiled", pred), (method, trial))}
    for row in rows:
        for name, folder in (("tiled", pred), (method, trial)):
            item = indexes[name][f"test/{row['id']}.png"]
            raw = np.load(folder / item["anomaly_map"], mmap_mode="r")
            shape = evaluator.target_size(*raw.shape, 512)
            scores[name].append(evaluator._resize_amap(raw, *shape).ravel())
        mask = (evaluator._resize_mask(evaluator.load_gt_mask(str(args.data_root / row["mask"])), *shape)
                if row["label"] else np.zeros(shape, dtype=np.uint8))
        masks.append(mask.ravel())
    result = {}
    for i, row in enumerate(rows):
        if row["label"]:
            gt = np.concatenate(masks[:i] + masks[i+1:])
            result[row["id"]] = {name: pr_metrics(gt, np.concatenate(values[:i] + values[i+1:]), curve)[0]
                                 for name, values in scores.items()}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data-root", "split", "case", "integrated", "official-dir", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.official_dir.resolve()))
    import eval_offline
    import metrics

    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    normal = training_images(args.data_root, CATEGORY)
    model, digest = load_validated_model(args.integrated, normal, TiledPatchCoreWithStatisticalImageScore)
    args.out.mkdir(parents=True, exist_ok=False)
    scale = max(1.0, float(np.median([np.quantile(line_contrast(load_rgb(p), dark_only=True), 0.99)
                                     for p in normal])))
    split = read(args.split)
    dev = development_cases(split)[CATEGORY]
    hold = [{**r, "id": sha256(r["image"].encode()).hexdigest()[:20]} for r in split["holdout"]
            if r["category"] == CATEGORY]
    if len(dev) != 34 or len(hold) != 9 or {r["id"] for r in dev} & {r["id"] for r in hold}:
        raise ValueError("Unexpected bottle split")
    result = {"category": CATEGORY, "device": "cpu", "normal_images": len(normal), "contrast_scale": scale,
              "checkpoint_sha256": digest, "split_sha256": sha256(args.split.read_bytes()).hexdigest()}
    print("Calibrated on", len(normal), "normal images, scale", scale, flush=True)
    def adjust(image, base):
        return weight_heat(base, line_contrast(image, dark_only=True), scale)

    for tag, rows, source, pred in (("development", dev, args.case, args.case / "pred"),
                                    ("holdout", hold, args.integrated, args.integrated / "input/pred")):
        result[tag] = evaluate_split(args, rows, source, pred, model, adjust, "dark", args.out / tag,
                                     eval_offline, metrics.precision_recall_curve)
        write(args.out / "result.json", result)
    result["holdout_omit_one_defect_image_pixel_ap"] = holdout_sensitivity(
        args, hold, args.integrated / "input/pred", args.out / "holdout", eval_offline, metrics.precision_recall_curve)
    write(args.out / "result.json", result)


if __name__ == "__main__":
    main()
