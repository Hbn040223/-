"""Compare matched development samples and quantify high-scoring normal regions."""

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def recall_threshold(scores, target=0.90):
    """Return the largest threshold that keeps at least the requested recall."""
    keep = math.ceil(scores.size * target)
    if keep == 0:
        raise ValueError("Recall requires positive examples")
    return np.partition(scores, scores.size - keep)[scores.size - keep]


def normal_errors(group):
    scores = np.asarray(group["scores"])
    abnormal = np.asarray(group["labels"]).astype(bool)
    threshold = recall_threshold(scores[abnormal])
    maps = group["amaps"]
    masks = group["masks"].astype(bool)
    pixel_threshold = recall_threshold(maps[masks])
    coverage = [float(np.mean(amap[mask] >= np.quantile(amap, 0.99)))
                for amap, mask in zip(maps[abnormal], masks[abnormal]) if mask.any()]
    return {
        "normal_images": int((~abnormal).sum()),
        "defect_images": int(abnormal.sum()),
        "false_alarm_images_at_90_image_recall": int((scores[~abnormal] >= threshold).sum()),
        "actual_image_recall": float(np.mean(scores[abnormal] >= threshold)),
        "false_positive_pixels_on_normal_images_at_90_pixel_recall": float(np.mean(maps[~abnormal] >= pixel_threshold)),
        "actual_pixel_recall": float(np.mean(maps[masks] >= pixel_threshold)),
        "mean_defect_coverage_in_top_1_percent_pixels": float(np.mean(coverage)),
        "defect_images_with_nonempty_resized_mask": len(coverage),
    }


def load_diagnostic_group(folder, selection, resize, evaluator):
    predictions = read(folder / "pred/pred.json")
    labels, scores, maps, masks = [], [], [], []
    for row in selection:
        image_id = row["id"]
        prediction = predictions[f"test/{image_id}.png"]
        amap = np.load(folder / "pred" / prediction["anomaly_map"], mmap_mode="r", allow_pickle=False)
        height, width = evaluator.target_size(*amap.shape, resize)
        if row["label"]:
            mask_path = folder / "evaluation/dataset/ground_truth/anomaly" / f"{image_id}_mask.png"
            mask = evaluator.load_gt_mask(str(mask_path))
            mask = evaluator._resize_mask(mask, height, width) if mask.shape != (height, width) else mask
        else:
            mask = np.zeros((height, width), dtype=np.uint8)
        if amap.shape != (height, width):
            amap = evaluator._resize_amap(amap, height, width)
        labels.append(row["label"])
        scores.append(prediction["anomaly_score"])
        maps.append(amap)
        masks.append(mask)
    return dict(labels=labels, scores=scores, amaps=np.stack(maps), masks=np.stack(masks))


def compare_case(folders, evaluator):
    selection = read(folders["baseline"] / "selection.json")
    baseline_train = read(folders["baseline"] / "model/training.json")
    resize = read(folders["baseline"] / "evaluation/result.json")["config"]["resize_long_edge"]
    result = {}
    for method, folder in folders.items():
        if read(folder / "selection.json") != selection:
            raise ValueError(f"Unpaired development samples in {folder}")
        train = read(folder / "model/training.json")
        for field in ("device", "weights_sha256", "image_size"):
            if train[field] != baseline_train[field]:
                raise ValueError(f"Training setting {field} differs in {folder}")
        if [Path(p).name for p in train["normal_images"]] != [Path(p).name for p in baseline_train["normal_images"]]:
            raise ValueError(f"Unpaired normal training images in {folder}")
        pred = read(folder / "pred/inference.json")
        evaluation = read(folder / "evaluation/result.json")
        if (not pred["state_unchanged"] or evaluation["meta"]["n_matched"] != len(selection)
                or evaluation["config"]["resize_long_edge"] != resize):
            raise ValueError(f"Incomplete evaluation in {folder}")
        group = load_diagnostic_group(folder, selection, resize, evaluator)
        result[method] = dict(metrics=evaluation["result"], errors=normal_errors(group),
                              train_images=len(train["normal_images"]), dev_images=len(selection),
                              train_seconds=train["training_seconds_including_io_load_and_save"],
                              checkpoint_bytes=(folder / "model/output.bin").stat().st_size)
        del group
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", nargs="+", type=Path, required=True, help="Historical per-category output directories")
    parser.add_argument("--patchcore", type=Path, required=True)
    parser.add_argument("--tiles", type=Path)
    parser.add_argument("--fused", type=Path)
    parser.add_argument("--fine", type=Path)
    parser.add_argument("--hybrid", type=Path)
    parser.add_argument("--official-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    candidates = {
        name: getattr(args, name)
        for name in ("tiles", "fused", "fine", "hybrid")
        if getattr(args, name) is not None
    }
    if not candidates:
        parser.error("Provide at least one candidate via --tiles, --fused, --fine or --hybrid")
    sys.path.insert(0, str(args.official_dir.resolve()))
    import eval_offline

    result = {}
    for baseline in args.baseline:
        category = baseline.name
        folders = {"baseline": baseline, "patchcore": args.patchcore / category}
        folders.update({name: source / category for name, source in candidates.items()})
        result[category] = compare_case(folders, eval_offline)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)


if __name__ == "__main__":
    main()
