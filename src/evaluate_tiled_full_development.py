"""Evaluate tiled localization across the fixed 30-category development set."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import torch

from baseline import TiledPatchCoreNormalFeatureModel, WEIGHT_SHA256, load_pretrained
from compare_patchcore import read
from compare_tiled_localization import compare_case
from omni_ad import load_rgb, training_images


METRICS = ("pixel_ap", "pixel_f1", "image_ap", "image_f1")
COMBINATION = "global_with_tiled_localization"


def write(path, value):
    pending = path.with_suffix(".partial")
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pending.replace(path)


def development_cases(split):
    cases = defaultdict(list)
    for row in split["development"]:
        cases[row["category"]].append({**row, "id": sha256(row["image"].encode()).hexdigest()[:20]})
    if len(cases) != 30 or sum(map(len, cases.values())) != 1760:
        raise ValueError("Expected all 30 categories and 1760 development images")
    return {category: sorted(rows, key=lambda row: (row["label"], row["image"]))
            for category, rows in sorted(cases.items())}


def find_case(roots, category):
    choices = [root / category for root in roots if (root / category / "selection.json").is_file()]
    if len(choices) > 1:
        raise ValueError(f"Ambiguous run for {category}")
    return choices[0] if choices else None


def pr_metrics(labels, scores, precision_recall_curve):
    precision, recall, _ = precision_recall_curve(labels, scores)
    ap = max(0.0, -float(np.sum(np.diff(recall) * precision[:-1])))
    precision, recall = precision[:-1], recall[:-1]
    f1 = float(np.max(2 * precision * recall / (precision + recall + 1e-7)))
    return ap, f1


def predict_and_score(model, selection, root, evaluator, pr_curve):
    labels, scores, maps, masks = [], [], [], []
    for row in selection:
        image = load_rgb(root / row["image"])
        score, amap = model.predict(image)
        raw_shape = (image.height, image.width)
        if amap.shape != raw_shape or not np.isfinite(amap).all() or not 0 <= score <= 1:
            raise ValueError(f"Invalid prediction for {row['id']}")
        shape = evaluator.target_size(*raw_shape, 512)
        if row["label"]:
            mask = evaluator.load_gt_mask(str(root / row["mask"]))
            if mask.shape != raw_shape:
                raise ValueError(f"Misaligned pixel label for {row['id']}")
            if mask.shape != shape:
                mask = evaluator._resize_mask(mask, *shape)
        else:
            mask = np.zeros(shape, dtype=np.uint8)
        if amap.shape != shape:
            amap = evaluator._resize_amap(amap, *shape)
        else:
            amap = amap.astype(np.float64)
        labels.append(row["label"])
        scores.append(score)
        maps.append(amap.ravel())
        masks.append(mask.ravel())
    pixel_ap, pixel_f1 = pr_metrics(np.concatenate(masks), np.concatenate(maps), pr_curve)
    image_ap, image_f1 = pr_metrics(labels, scores, pr_curve)
    return dict(pixel_ap=pixel_ap, pixel_f1=pixel_f1, image_ap=image_ap, image_f1=image_f1)


def score_case(args, category, selection, baseline, cached, evaluator, metrics):
    baseline_eval = read(baseline / "evaluation/result.json")
    baseline_train = read(baseline / "model/training.json")
    normal = training_images(args.data_root, category)
    if (baseline_train["device"] != "cpu" or baseline_train["image_size"] != 256
            or baseline_train["weights_sha256"] != WEIGHT_SHA256
            or [path.name for path in normal] != [Path(name).name for name in baseline_train["normal_images"]]
            or baseline_eval["config"]["resize_long_edge"] != 512
            or baseline_eval["meta"]["n_matched"] != len(selection)):
        raise ValueError(f"Unpaired baseline for {category}")

    if cached:
        compared = compare_case(baseline, cached, metrics.evaluate)
        trial = compared["tiled_patchcore"]["metrics"]
    else:
        torch.manual_seed(0)
        model = TiledPatchCoreNormalFeatureModel(256)
        load_pretrained(model, args.weights)
        model.fit(load_rgb(path) for path in normal)
        before = {key: value.clone() for key, value in model.state_dict().items()}
        trial = predict_and_score(model, selection, args.data_root, evaluator, metrics.precision_recall_curve)
        if any(not torch.equal(value, before[key]) for key, value in model.state_dict().items()):
            raise ValueError(f"Inference changed model state for {category}")

    control = {name: baseline_eval["result"][name] for name in METRICS}
    tiled = {name: trial[name] for name in METRICS}
    return {
        "train_images": len(normal),
        "development_images": len(selection),
        "reused_official_tiled_result": cached is not None,
        "baseline": control,
        "tiled_patchcore": tiled,
        COMBINATION: tiled | {name: value for name, value in control.items() if name.startswith("image_")},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data-root", "split", "weights", "official-dir", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, nargs="+", required=True)
    parser.add_argument("--cached-tiles", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.official_dir.resolve()))
    import eval_offline
    import metrics

    torch.set_num_threads(2)
    cases = development_cases(read(args.split))
    sources = [Path(__file__), Path(__file__).with_name("baseline.py"), args.split, args.weights,
               args.official_dir / "eval_offline.py", args.official_dir / "metrics.py"]
    config = {"device": "cpu", "torch": str(torch.__version__), "resize_long_edge": 512,
              "source_sha256": {str(path): sha256(path.read_bytes()).hexdigest() for path in sources}}
    args.out.mkdir(parents=True, exist_ok=True)
    config_file = args.out / "config.json"
    if config_file.is_file() and read(config_file) != config:
        raise ValueError("Analysis settings differ from the existing run")
    write(config_file, config)

    paired = {}
    for category, selection in cases.items():
        baseline = find_case(args.baseline, category)
        if baseline is None or read(baseline / "selection.json") != selection:
            raise ValueError(f"Unpaired development samples for {category}")
        paired[category] = baseline, find_case(args.cached_tiles, category)

    results = {}
    for index, (category, selection) in enumerate(cases.items(), 1):
        target = args.out / f"{category}.json"
        print(f"[{index}/{len(cases)}] {category} ({len(selection)} images)", flush=True)
        if target.is_file():
            record = read(target)
        else:
            record = score_case(args, category, selection, *paired[category], eval_offline, metrics)
            write(target, record)
        results[category] = record
        print(f"  Pixel AP {record['baseline']['pixel_ap']:.2%} → {record[COMBINATION]['pixel_ap']:.2%}",
              flush=True)

    macro = {method: {key: float(np.mean([row[method][key] for row in results.values()])) for key in METRICS}
             for method in ("baseline", "tiled_patchcore", COMBINATION)}
    write(args.out / "summary.json",
          {"config": config, "development_images": sum(map(len, cases.values())),
           "macro_mean": macro, "categories": results})
    print(json.dumps(macro, indent=2), flush=True)


if __name__ == "__main__":
    main()
