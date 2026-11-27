"""Compare paired single-layer and fusion runs on the same development images."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw


METRICS = ("pixel_ap", "pixel_f1", "pixel_aupro", "image_ap", "image_f1")
HARD_CASES = {
    "infusion_bottle_bottom5": "test/异物/018.png",
    "capacitor1": "test/烧伤/078.png",
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def compare(a, b, root):
    selection = read(a / "selection.json")
    if selection != read(b / "selection.json"):
        raise ValueError(f"Unpaired development images for {a.name}")
    trains = [read(folder / "model/training.json") for folder in (a, b)]
    for k in ("normal_images", "weights_sha256", "image_size", "device"):
        if trains[0][k] != trains[1][k]:
            raise ValueError(f"Training setting {k} differs for {a.name}")
    if [t.get("feature_mode", "layer2") for t in trains] != ["layer2", "layer1_layer2"]:
        raise ValueError("Expected layer2 baseline and layer1+layer2 candidate")
    result = dict(train=len(trains[0]["normal_images"]), dev=len(selection))
    sample = next(s for s in selection if s["image"] == f"{a.name}/{HARD_CASES[a.name]}")
    mask = np.asarray(Image.open(root / sample["mask"]).convert("L")) > 0
    image = Image.open(root / sample["image"]).convert("RGB")
    tiles = [image, Image.fromarray(mask).convert("RGB")]
    for tag, folder, train in zip(("baseline", "fusion"), (a, b), trains):
        evaluated = read(folder / "evaluation/result.json")
        speed = read(folder / "pred/inference.json")
        if evaluated["meta"]["n_matched"] != len(selection) or not speed["state_unchanged"]:
            raise ValueError(f"Incomplete or state-changing run: {folder}")
        predictions = read(folder / "pred/pred.json")
        pred = predictions[f"test/{sample['id']}.png"]
        amap = np.load(folder / "pred" / pred["anomaly_map"], allow_pickle=False)
        if amap.shape != mask.shape or not mask.any():
            raise ValueError(f"Misaligned or empty annotation: {sample['image']}")
        hit = (amap >= np.quantile(amap, 0.99)) & mask
        result[tag] = {k: evaluated["result"][k] for k in METRICS}
        result[tag].update(mean_ms=speed["mean_ms"], p95_ms=speed["p95_ms"],
                           train_s=train["training_seconds_including_io_load_and_save"],
                           hard_case_coverage=float(hit.sum()/mask.sum()))
        coverage = []
        for row in selection:
            if row["label"]:
                with Image.open(root / row["mask"]) as annotated:
                    gt = np.asarray(annotated.convert("L")) > 0
                score_path = predictions[f"test/{row['id']}.png"]["anomaly_map"]
                score = np.load(folder / "pred" / score_path, allow_pickle=False)
                coverage.append(float((score[gt] >= np.quantile(score, 0.99)).mean()))
        result[tag]["mean_defect_coverage"] = float(np.mean(coverage))
        result[tag]["defect_count"] = len(coverage)
        heat = cv2.applyColorMap((amap.clip(0, 1)*255).astype(np.uint8), cv2.COLORMAP_TURBO)
        tiles.append(Image.fromarray(cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)))
    result["hard_case"] = sample["image"]
    return result, tiles


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("baseline", "fusion", "data-root", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--deep-score", type=Path, help="Verify the deployable candidate against both source runs")
    parser.add_argument("--larger", type=Path, help="Include the paired single-layer, long-edge 384 experiment")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    categories = list(HARD_CASES)
    results = {}
    headings = ["Input", "Ground truth", "Single layer 256 (0-1)", "Fusion 256 (0-1)"]
    if args.larger:
        headings.append("Single layer 384 (0-1)")
    canvas = Image.new("RGB", (250 * len(headings), 460), "white")
    draw = ImageDraw.Draw(canvas)
    for i, text in enumerate(headings):
        draw.text((12 + 250*i, 8), text, fill="black")
    for i, category in enumerate(categories):
        result, tiles = compare(args.baseline / category, args.fusion / category, args.data_root)
        if args.larger:
            case = args.larger / category
            base = args.baseline / category
            fit = read(case / "model/training.json")
            ref = read(base / "model/training.json")
            if (read(case / "selection.json") != read(base / "selection.json")
                    or fit["feature_mode"] != "layer2" or fit["image_size"] != 384
                    or any(fit[k] != ref[k] for k in ("normal_images", "weights_sha256", "device"))):
                raise ValueError(f"Unpaired 384 experiment for {category}")
            official = read(case / "evaluation/result.json")
            timing = read(case / "pred/inference.json")
            if official["meta"]["n_matched"] != result["dev"] or not timing["state_unchanged"]:
                raise ValueError(f"Incomplete 384 evaluation for {category}")
            result["single_384"] = {k: official["result"][k] for k in METRICS}
            result["single_384"].update(mean_ms=timing["mean_ms"], p95_ms=timing["p95_ms"],
                                        train_s=fit["training_seconds_including_io_load_and_save"])
            sample = next(s for s in read(case / "selection.json") if s["image"] == result["hard_case"])
            prediction = read(case / "pred/pred.json")[f"test/{sample['id']}.png"]
            amap = np.load(case / "pred" / prediction["anomaly_map"], allow_pickle=False)
            heat = cv2.applyColorMap((amap.clip(0, 1)*255).astype(np.uint8), cv2.COLORMAP_TURBO)
            tiles.append(Image.fromarray(cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)))
        if args.deep_score:
            case = args.deep_score / category
            actual = read(case / "pred/pred.json")
            base = read(args.baseline / category / "pred/pred.json")
            fused_folder = args.fusion / category / "pred"
            fused = read(fused_folder / "pred.json")
            if actual.keys() != base.keys() or actual.keys() != fused.keys() or len(actual) != result["dev"]:
                raise ValueError(f"Unmatched candidate predictions for {category}")
            for key, row in actual.items():
                amap = np.load(case / "pred" / row["anomaly_map"], allow_pickle=False)
                expected = np.load(fused_folder / fused[key]["anomaly_map"], allow_pickle=False)
                if row["anomaly_score"] != base[key]["anomaly_score"] or not np.array_equal(amap, expected):
                    raise ValueError(f"Candidate differs from paired predictions for {category}/{key}")
            official = read(case / "evaluation/result.json")
            timing = read(case / "pred/inference.json")
            if official["meta"]["n_matched"] != len(actual) or not timing["state_unchanged"]:
                raise ValueError(f"Incomplete validation for {category}")
            result["deep_score"] = {k: official["result"][k] for k in METRICS}
            result["deep_score"].update(verified_images=len(actual), mean_ms=timing["mean_ms"], p95_ms=timing["p95_ms"])
        results[category] = result
        y = 36 + 212*i
        for col, tile in enumerate(tiles):
            tile.thumbnail((234, 170), Image.Resampling.NEAREST if col == 1 else Image.Resampling.LANCZOS)
            canvas.paste(tile, (col*250+(250-tile.width)//2, y+(170-tile.height)//2))
        draw.text((12, y+175), category + "  /  " + Path(result["hard_case"]).name, fill="black")
    canvas.save(args.out / "两类难例对照.png")
    (args.out / "两类融合对照.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
