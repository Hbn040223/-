"""Compare global statistical scores and tiled PatchCore localization on paired inputs."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

from compare_patchcore import read, recall_threshold


def load_case(folder, selection):
    if read(folder / "selection.json") != selection:
        raise ValueError(f"Unpaired development manifest in {folder}")
    predictions = read(folder / "pred/pred.json")
    keys = [f'test/{row["id"]}.png' for row in selection]
    if set(predictions) != set(keys) or len(predictions) != len(keys):
        raise ValueError(f"Incomplete predictions in {folder}")
    if not all((folder / "pred" / item["anomaly_map"]).is_file() for item in predictions.values()):
        raise ValueError(f"Missing pixel maps in {folder}")
    if not read(folder / "pred/inference.json")["state_unchanged"]:
        raise ValueError(f"Prediction changed model state in {folder}")
    evaluation = read(folder / "evaluation/result.json")
    if evaluation["meta"]["n_matched"] != len(selection):
        raise ValueError(f"Incomplete official evaluation in {folder}")
    return np.array([predictions[key]["anomaly_score"] for key in keys]), evaluation


def image_diagnostics(scores, labels):
    threshold = recall_threshold(scores[labels])
    return {
        "actual_recall": float(np.mean(scores[labels] >= threshold)),
        "false_alarms": int((scores[~labels] >= threshold).sum()),
        "normal_images": int((~labels).sum()),
    }


def compare_case(baseline, tiles, evaluate):
    selection = read(baseline / "selection.json")
    baseline_train = read(baseline / "model/training.json")
    tiles_train = read(tiles / "model/training.json")
    for key in ("device", "image_size", "weights_sha256"):
        if baseline_train[key] != tiles_train[key]:
            raise ValueError(f"Unpaired {key} for {baseline.name}")
    if tiles_train["feature_mode"] != "patchcore_layer2_tiles":
        raise ValueError(f"Unexpected localization method for {baseline.name}")
    normal_names = [Path(path).name for path in baseline_train["normal_images"]]
    if normal_names != [Path(path).name for path in tiles_train["normal_images"]]:
        raise ValueError(f"Unpaired normal training set for {baseline.name}")
    global_scores, global_eval = load_case(baseline, selection)
    tile_scores, tile_eval = load_case(tiles, selection)
    if global_eval["config"] != tile_eval["config"]:
        raise ValueError(f"Unpaired offline evaluator settings for {baseline.name}")
    labels = np.array([row["label"] for row in selection], dtype=bool)
    # Image metrics depend only on the global scores. Pixel metrics reuse the
    # exact tiled maps and labels from the existing official evaluation.
    empty = np.empty(0)
    replay_image_metrics = {name: value for name, value in evaluate(global_scores, labels, empty, empty).items()
                            if name.startswith("image_")}
    if any(not np.isclose(value, global_eval["result"][name], rtol=0, atol=1e-12)
           for name, value in replay_image_metrics.items()):
        raise ValueError(f"Image score replay differs for {baseline.name}")
    replay_pixel_metrics = {name: value for name, value in tile_eval["result"].items()
                            if name.startswith("pixel_")}
    global_errors = image_diagnostics(global_scores, labels)
    return {
        "train_images": len(normal_names),
        "development_images": len(selection),
        "baseline": {"metrics": global_eval["result"], "image_errors_at_90_recall": global_errors},
        "tiled_patchcore": {"metrics": tile_eval["result"],
                            "image_errors_at_90_recall": image_diagnostics(tile_scores, labels)},
        "global_with_tiled_localization": {"metrics": replay_image_metrics | replay_pixel_metrics,
                                           "image_errors_at_90_recall": global_errors},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, nargs="+", required=True)
    parser.add_argument("--tiles", type=Path, nargs="+", required=True)
    parser.add_argument("--official-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.official_dir.resolve()))
    from metrics import evaluate

    products = {}
    for baseline in args.baseline:
        category = baseline.name
        matches = [root / category for root in args.tiles if (root / category / "selection.json").is_file()]
        if len(matches) != 1 or category in products:
            raise ValueError(f"Expected one complete tiled run per baseline: {category}")
        products[category] = compare_case(baseline, matches[0], evaluate)
    methods = ("baseline", "tiled_patchcore", "global_with_tiled_localization")
    macro_mean = {method: {name: float(np.mean([item[method]["metrics"][name] for item in products.values()]))
                           for name in next(iter(products.values()))[method]["metrics"]}
                  for method in methods}
    report = {"categories": products, "macro_mean": macro_mean,
              "development_images": sum(item["development_images"] for item in products.values())}
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps(macro_mean, indent=2))


if __name__ == "__main__":
    main()
