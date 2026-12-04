"""Compare background downweighting for the infusion-bottle image score."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

from baseline import PatchCoreWithStatisticalImageScore, load_model
from compare_patchcore import read, recall_threshold
from omni_ad import load_rgb


CATEGORY = "infusion_bottle_bottom5"
# The envelope was drawn around bottle silhouettes on the normal training images.
REGION_CENTER = (0.55, 0.50)
REGION_RADII = (0.475, 0.45)
REGION_EXPONENT = 3
BACKGROUND_WEIGHT = 0.5


def bottle_region(width, height):
    """Identify the bottle envelope in the valid, unpadded image area."""
    x = ((torch.arange(width) + 0.5) / width - REGION_CENTER[0]).abs() / REGION_RADII[0]
    y = ((torch.arange(height) + 0.5) / height - REGION_CENTER[1]).abs() / REGION_RADII[1]
    return y[:, None].pow(REGION_EXPONENT) + x[None, :].pow(REGION_EXPONENT) <= 1


@torch.inference_mode()
def gather_scores(model, data_root, selection, reference_predictions):
    scores = []
    regions = {}
    for row in selection:
        image = load_rgb(data_root / row["image"])
        features, (width, height) = model.encode(image)
        grid = model.score_grid(features, model.feature_mean, model.feature_variance, model.statistical_scale)
        valid = grid[0, 0, :height, :width]
        k = max(1, valid.numel() // 100)
        reference = reference_predictions[f'test/{row["id"]}.png']["anomaly_score"]
        original = float(valid.flatten().topk(k).values.mean())
        if original != reference:
            raise ValueError(f"Reference score does not match for {row['id']}")
        size = (width, height)
        if size not in regions:
            regions[size] = bottle_region(width, height)
        region = regions[size]
        weighted = torch.where(region, valid, valid * BACKGROUND_WEIGHT)
        adjusted = float(weighted.flatten().topk(k).values.mean())
        scores.append({
            "id": row["id"],
            "image": row["image"],
            "label": row["label"],
            "reference": original,
            "bottle_region": adjusted,
        })
    return scores


def summarize(rows, method, evaluate):
    scores = np.array([row[method] for row in rows], dtype=np.float64)
    defects = np.array([row["label"] for row in rows], dtype=bool)
    threshold = recall_threshold(scores[defects])
    predicted = scores >= threshold
    # The official evaluator only uses scores and labels for the image metrics.
    empty = np.empty(0)
    image_metrics = {
        name: value for name, value in evaluate(scores, defects, empty, empty).items()
        if name.startswith("image_")
    }
    return {
        "metrics": image_metrics,
        "recall_threshold": float(threshold),
        "detected_defects": int((predicted & defects).sum()),
        "defect_images": int(defects.sum()),
        "false_alarms": int((predicted & ~defects).sum()),
        "normal_images": int((~defects).sum()),
        "false_alarm_files": [row["image"] for row, hit in zip(rows, predicted) if hit and not row["label"]],
        "missed_defect_files": [row["image"] for row, hit in zip(rows, predicted) if not hit and row["label"]],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True, help="Prior bottle category run directory")
    parser.add_argument("--official-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.official_dir.resolve()))
    from metrics import evaluate

    torch.set_num_threads(2)
    selection = read(args.reference / "selection.json")
    if not selection or any(row["category"] != CATEGORY for row in selection):
        raise ValueError("The fixed bottle region is valid only for the infusion-bottle category")
    predictions = read(args.reference / "pred/pred.json")
    if predictions.keys() != {f'test/{row["id"]}.png' for row in selection} or len(predictions) != len(selection):
        raise ValueError("Reference prediction IDs do not match the development manifest")
    model = load_model(args.reference / "model/output.bin")
    if not isinstance(model, PatchCoreWithStatisticalImageScore):
        raise ValueError("The comparison requires the fitted dual-score checkpoint")

    rows = gather_scores(model, args.data_root, selection, predictions)
    baseline = summarize(rows, "reference", evaluate)
    official_reference = read(args.reference / "evaluation/result.json")["result"]
    if any(value != official_reference[name] for name, value in baseline["metrics"].items()):
        raise ValueError("The control failed to reproduce the official image metrics")
    result = {
        "category": CATEGORY,
        "reference": str(args.reference.resolve()),
        "region": {
            "center_xy": REGION_CENTER,
            "radii_xy": REGION_RADII,
            "exponent": REGION_EXPONENT,
            "outside_weight": BACKGROUND_WEIGHT,
        },
        "reference_scores_reproduced": len(rows),
        "reference_image_score": baseline,
        "region_image_score": summarize(rows, "bottle_region", evaluate),
        "pixel_metrics_from_reused_maps": {
            name: value for name, value in official_reference.items() if name.startswith("pixel_")
        },
        "per_image": rows,
    }
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
    for method in ("reference_image_score", "region_image_score"):
        summary = result[method]
        print(
            f"{method}: AP {summary['metrics']['image_ap']:.2%}, "
            f"detected {summary['detected_defects']}/{summary['defect_images']}, "
            f"false alarms {summary['false_alarms']}/{summary['normal_images']}"
        )


if __name__ == "__main__":
    main()
