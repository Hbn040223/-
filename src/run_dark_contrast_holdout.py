"""Package frozen ceramic dark contrast and replay every holdout category via the platform prediction adapter."""

import argparse
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import shutil
from statistics import mean
import sys

import numpy as np
from PIL import Image
import torch

from compare_patchcore import read
from evaluate_tiled_full_development import METRICS, find_case, write
from platform_entry import run as platform_run


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def checkpoint_for(args, name, prior, destination):
    if "candidate_sha256" in prior:
        source = args.integrated / name / "model/output.bin"
        expected = prior["candidate_sha256"]
    else:
        case = find_case(args.baseline, name)
        if case is None:
            raise FileNotFoundError(f"No baseline checkpoint for {name}")
        source = case / "model/output.bin"
        expected = prior["baseline_sha256"]
    if digest(source) != expected:
        raise ValueError(f"Frozen checkpoint differs for {name}")
    if name != "ceramic_wafer":
        shutil.copyfile(source, destination)
        return expected
    calibration = read(args.contrast / "result.json")
    extra = args.bank_run / "extra_descriptors.pt"
    if digest(extra) != calibration["extra_sha256"] or calibration["split_sha256"] != digest(args.split):
        raise ValueError("Unexpected ceramic calibration inputs")
    checkpoint = torch.load(source, map_location="cpu", weights_only=True)
    checkpoint["ceramic_dark_contrast"] = {
        "extra_descriptors": torch.load(extra, map_location="cpu", weights_only=True)["targeted"],
        "scale": calibration["normal_contrast_scales"]["dark"],
    }
    torch.save(checkpoint, destination)
    return digest(destination)


def score_predictions(rows, pred_dir, root, evaluator, official_metrics):
    predictions = read(pred_dir / "pred.json")
    if set(predictions) != {f"test/{r['id']}.png" for r in rows}:
        raise ValueError("Mismatch between prediction IDs and the fixed holdout")
    maps, masks, scores, labels = [], [], [], []
    for row in rows:
        entry = predictions[f"test/{row['id']}.png"]
        heat = evaluator.load_anomaly_map(str(pred_dir / entry["anomaly_map"]))
        with Image.open(root / row["image"]) as img:
            shape = img.height, img.width
        if heat.shape != shape:
            raise ValueError(f"Wrong heatmap size for {row['id']}")
        target = evaluator.target_size(*shape, 512)
        if row["label"]:
            mask = evaluator.load_gt_mask(str(root / row["mask"]))
            if mask.shape != shape:
                raise ValueError("Wrong mask size")
            mask = mask if target == shape else evaluator._resize_mask(mask, *target)
        else:
            mask = np.zeros(target, dtype=np.uint8)
        maps.append(heat if target == shape else evaluator._resize_amap(heat, *target))
        masks.append(mask)
        scores.append(entry["anomaly_score"])
        labels.append(row["label"])
    actual = official_metrics.evaluate(scores, labels, maps, masks, compute_pro_flag=False, device="cpu")
    return {key: float(actual[key]) for key in METRICS}


def verify_ceramic(pred_dir, reference):
    previous = read(reference / "pred.json")
    current = read(pred_dir / "pred.json")
    if current.keys() != previous.keys():
        raise ValueError("Different ceramic inputs")
    for key, entry in current.items():
        old = previous[key]
        if (entry["anomaly_score"] != old["anomaly_score"] or not np.array_equal(
                np.load(pred_dir / entry["anomaly_map"], mmap_mode="r"),
                np.load(reference / old["anomaly_map"], mmap_mode="r"))):
            raise ValueError(f"Ceramic integrated prediction drifted for {key}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data-root", "split", "integrated", "bank-run", "contrast", "official-dir", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--baseline", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.official_dir.resolve()))
    import eval_offline
    import metrics

    torch.set_num_threads(2)
    old = read(args.integrated / "summary.json")
    split = read(args.split)
    if old["split_sha256"] != digest(args.split):
        raise ValueError("Split differs from previous comparison")
    groups = defaultdict(list)
    for row in split["holdout"]:
        groups[row["category"]].append({**row, "id": sha256(row["image"].encode()).hexdigest()[:20]})
    if set(groups) != old["categories"].keys() or len(groups) != 29 or sum(map(len, groups.values())) != 448:
        raise ValueError("Incomplete 29-category holdout")

    args.out.mkdir(parents=True, exist_ok=False)
    results = {}
    for i, name in enumerate(["ceramic_wafer", *sorted(groups.keys() - {"ceramic_wafer"})], 1):
        rows = groups[name]
        folder = args.out / name
        mount = folder / "input"
        images = mount / "imgs"
        images.mkdir(parents=True)
        for row in rows:
            shutil.copyfile(args.data_root / row["image"], images / (row["id"] + ".png"))
        model = mount / "model/output.bin"
        model.parent.mkdir()
        model_hash = checkpoint_for(args, name, old["categories"][name], model)
        write(folder / "selection.json", rows)
        write(mount / "param.json", {"algorithmType": 103, "platType": 1, "modelPath": "/model/output.bin",
                                     "imagePath": "/imgs"})
        platform_run(argparse.Namespace(mode="predict", device="cpu", input=mount, output=folder / "display"))
        pred = mount / "pred"
        metadata = read(pred / "inference.json")
        if not metadata["state_unchanged"] or len(metadata["images"]) != len(rows):
            raise ValueError(f"Incomplete or unfrozen run for {name}")
        if name == "ceramic_wafer":
            verify_ceramic(pred, args.contrast / "official_predictions")
        current = score_predictions(rows, pred, args.data_root, eval_offline, metrics)
        if not all(np.isfinite(list(current.values()))):
            raise ValueError(f"Nonfinite metrics for {name}")
        results[name] = {"images": len(rows), "checkpoint_sha256": model_hash, "metrics": current}
        write(folder / "metrics.json", results[name])
        print(f"[{i}/29] {name}, n={len(rows)}, pixel AP={current['pixel_ap']:.5%}", flush=True)
    macro = {k: mean(v["metrics"][k] for v in results.values()) for k in METRICS}
    report = {"images": sum(v["images"] for v in results.values()), "categories": results,
              "device": "cpu", "split_sha256": digest(args.split), "macro": macro,
              "previous_macro": old["macro"]["candidate"], "ceramic_exact_maps_and_scores": len(groups["ceramic_wafer"])}
    write(args.out / "summary.json", report)
    print(macro, flush=True)


if __name__ == "__main__":
    main()
