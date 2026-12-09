"""Validate the four development-selected tiled models on the fixed holdout set."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import sys

import torch

from baseline import NormalFeatureModel, TiledPatchCoreNormalFeatureModel, WEIGHT_SHA256, load_model
from compare_patchcore import read
from evaluate_tiled_full_development import COMBINATION, METRICS, find_case, predict_and_score, write
from omni_ad import training_images


SELECTED = ("infusion_bottle_bottom5", "ceramic_wafer", "iron_lattice", "spindle_top")


def load_validated_model(folder, normal, model_type):
    metadata = read(folder / "model/training.json")
    if (metadata["device"] != "cpu" or metadata["image_size"] != 256
            or metadata["weights_sha256"] != WEIGHT_SHA256
            or [Path(path).name for path in metadata["normal_images"]] != [path.name for path in normal]):
        raise ValueError(f"Unpaired normal-training configuration in {folder}")
    checkpoint = folder / "model/output.bin"
    model = load_model(checkpoint)
    if type(model) is not model_type or model.image_size != 256:
        raise ValueError(f"Unexpected fitted model in {folder}")
    return model, sha256(checkpoint.read_bytes()).hexdigest()


def predict_frozen(model, selection, root, evaluator, metrics):
    state = {key: value.clone() for key, value in model.state_dict().items()}
    scores = predict_and_score(model, selection, root, evaluator, metrics.precision_recall_curve)
    if any(not torch.equal(value, state[key]) for key, value in model.state_dict().items()):
        raise ValueError("Fitted model state changed during holdout inference")
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data-root", "split", "official-dir", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, nargs="+", required=True)
    parser.add_argument("--tiles", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    sys.path.insert(0, str(args.official_dir.resolve()))
    import eval_offline
    import metrics

    torch.set_num_threads(2)
    split = read(args.split)
    development = {row["image"] for row in split["development"]}
    paths = {row["image"] for row in split["holdout"]}
    if len(paths) != 448 or len(paths) != len(split["holdout"]) or development & paths:
        raise ValueError("Unexpected or overlapping holdout split")
    products = {}
    for category in SELECTED:
        rows = [row for row in split["holdout"] if row["category"] == category]
        selection = [{**row, "id": sha256(row["image"].encode()).hexdigest()[:20]} for row in rows]
        if {row["label"] for row in selection} != {0, 1}:
            raise ValueError(f"Holdout class lacks both labels for {category}")
        baseline_folder, tiled_folder = find_case(args.baseline, category), find_case(args.tiles, category)
        if baseline_folder is None or tiled_folder is None:
            raise FileNotFoundError(f"Missing paired training results for {category}")
        if read(baseline_folder / "selection.json") != read(tiled_folder / "selection.json"):
            raise ValueError(f"Mismatched development runs for {category}")
        normal = training_images(args.data_root, category)
        baseline, baseline_hash = load_validated_model(baseline_folder, normal, NormalFeatureModel)
        tiled, tiled_hash = load_validated_model(tiled_folder, normal, TiledPatchCoreNormalFeatureModel)
        control = predict_frozen(baseline, selection, args.data_root, eval_offline, metrics)
        trial = predict_frozen(tiled, selection, args.data_root, eval_offline, metrics)
        products[category] = {
            "images": len(selection),
            "defect_images": sum(row["label"] for row in selection),
            "normal_training_images": len(normal),
            "checkpoint_sha256": {"baseline": baseline_hash, "tiled_patchcore": tiled_hash},
            "baseline": control,
            "tiled_patchcore": trial,
            COMBINATION: trial | {key: value for key, value in control.items() if key.startswith("image_")},
        }
        print(f"{category}: {len(selection)} images, pixel AP {control['pixel_ap']:.2%} → {trial['pixel_ap']:.2%}",
              flush=True)

    macro = {method: {key: mean(row[method][key] for row in products.values()) for key in METRICS}
             for method in ("baseline", "tiled_patchcore", COMBINATION)}
    write(args.out, {
        "device": "cpu",
        "model_input_long_edge": 256,
        "scoring_long_edge": 512,
        "split_sha256": sha256(args.split.read_bytes()).hexdigest(),
        "holdout_images": sum(row["images"] for row in products.values()),
        "categories": products,
        "macro_mean": macro,
    })
    print(json.dumps(macro, indent=2), flush=True)


if __name__ == "__main__":
    main()
