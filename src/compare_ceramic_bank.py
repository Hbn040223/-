"""Test equal-size random and high-distance normal bank additions for tiled ceramic localization."""

import argparse
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import torch
from PIL import Image

from baseline import TiledPatchCoreNormalFeatureModel
from calibrate_ceramic_positions import evaluate
from compare_patchcore import read
from evaluate_tiled_full_development import development_cases, write
from omni_ad import load_rgb, training_images
from validate_tiled_holdout import load_validated_model


def lower_left_features(model, image):
    width, height = image.size
    box = next(b for b in model.crop_boxes(image.size) if b[0] == 0 and b[1] > 0)
    features, (rw, rh) = model.encode(image.crop(box))
    stride = model.descriptor_stride
    grid = features[0, :, :(rh+stride-1)//stride, :(rw+stride-1)//stride].permute(1, 2, 0)
    ys, xs = torch.meshgrid(torch.arange(grid.shape[0]), torch.arange(grid.shape[1]), indexing="ij")
    x = ((xs + 0.5) * stride / rw * box[2]) / width
    y = (box[1] + (ys + 0.5) * stride / rh * (box[3] - box[1])) / height
    region = (x <= 0.10) & (y >= 0.50) & (y <= 0.95)
    return grid.reshape(-1, grid.shape[-1]), region.flatten()


def distances(points, bank):
    return torch.cdist(points, bank).amin(1) / points.shape[-1]**0.5


@torch.inference_mode()
def mine(model, normal):
    hard, random = [], []
    rng = torch.Generator().manual_seed(0)
    for path in normal:
        points, region = lower_left_features(model, load_rgb(path))
        eligible = points[region]
        hard.append(eligible[distances(eligible, model.bank).argmax()])
        random.append(points[torch.randint(len(points), (), generator=rng)])
    return {"random": torch.stack(random), "targeted": torch.stack(hard)}


@torch.inference_mode()
def diagnose(model, original, added, rows, root):
    records = {k: [] for k in ("tiled", *added)}
    banks = {"tiled": original, **{k: torch.cat((original, v)) for k, v in added.items()}}
    for row in rows:
        if row["label"]:
            continue
        points, region = lower_left_features(model, load_rgb(root / row["image"]))
        for name, bank in banks.items():
            d = distances(points, bank)
            records[name].append([float(torch.quantile(d[area], 0.9)) for area in (region, ~region)])
    return {k: dict(zip(("region_p90", "other_p90"), np.mean(v, axis=0).tolist())) for k, v in records.items()}


def compare_split(args, rows, model, original, added, pred_dir, official, curve):
    def infer(row):
        return model.predict(load_rgb(args.data_root / row["image"]))[1]

    results = {}
    for name in ("tiled", *added):
        model.bank = original if name == "tiled" else torch.cat((original, added[name]))
        record = evaluate(args, None, rows, pred_dir, official, curve, False,
                          predict_map=None if name == "tiled" else infer)
        results[name] = record
        print(name, record["pixel_ap"], record["pixel_f1"], record["small_mean_top1pct_recall"], flush=True)
    return results


def examples(args, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    predictions = read(args.case / "pred/pred.json")
    plt.rcParams["font.family"] = "Microsoft YaHei"
    fig, axes = plt.subplots(2, 3, figsize=(8.5, 5.8), layout="constrained")
    selected = []
    for label in (0, 1):
        group = sorted((r for r in rows if r["label"] == label), key=lambda r: r["id"])
        for ax, row in zip(axes[label], (group[0], group[len(group)//2], group[-1])):
            image = load_rgb(args.data_root / row["image"])
            w, h = image.size
            if label:
                with Image.open(args.data_root / row["mask"]) as gt:
                    yy, xx = np.nonzero(np.asarray(gt.convert("L")))
                i = np.argmin((yy - np.median(yy))**2 + (xx - np.median(xx))**2)
                y, x = int(yy[i]), int(xx[i])
            else:
                amap = np.load(args.case / "pred" / predictions[f"test/{row['id']}.png"]["anomaly_map"], mmap_mode="r")
                roi = amap[h//2:int(h*0.95), :w//10]
                y, x = np.unravel_index(roi.argmax(), roi.shape)
                y, x = int(y + h//2), int(x)
            left, top = max(0, min(x-128, w-256)), max(0, min(y-128, h-256))
            ax.imshow(image.crop((left, top, left+256, top+256)))
            ax.plot(x-left, y-top, marker="o", markersize=15, markerfacecolor="none", markeredgecolor="#ffab36")
            ax.set_title(("正常高分区" if not label else "标注裂纹") + " · " + Path(row["image"]).stem)
            ax.set_axis_off()
            selected.append({"image": row["image"], "x": x, "y": y, "left": left, "top": top})
    fig.savefig(args.out / "crops.png", dpi=160)
    plt.close(fig)
    return selected


def inspect_region(rows, pred_dir, evaluator, root):
    predictions = read(pred_dir / "pred.json")
    counts = {"normal_images": 0, "peak_in_region": 0, "crack_images": 0,
              "crack_images_in_region": 0, "crack_pixels": 0, "crack_pixels_in_region": 0}
    for row in rows:
        if row["label"]:
            mask = evaluator.load_gt_mask(str(root / row["mask"]))
            h, w = evaluator.target_size(*mask.shape, 512)
            yy, xx = np.nonzero(evaluator._resize_mask(mask, h, w))
            x, y = (xx + 0.5) / w, (yy + 0.5) / h
            hits = int(((x <= 0.10) & (y >= 0.50) & (y <= 0.95)).sum())
            counts["crack_images"] += 1
            counts["crack_images_in_region"] += int(hits > 0)
            counts["crack_pixels"] += len(xx)
            counts["crack_pixels_in_region"] += hits
            continue
        raw = np.load(pred_dir / predictions[f"test/{row['id']}.png"]["anomaly_map"], mmap_mode="r")
        h, w = evaluator.target_size(*raw.shape, 512)
        scores = evaluator._resize_amap(raw, h, w)
        yy, xx = np.nonzero(scores == scores.max())
        x, y = (xx + 0.5) / w, (yy + 0.5) / h
        counts["normal_images"] += 1
        counts["peak_in_region"] += int(((x <= 0.10) & (y >= 0.50) & (y <= 0.95)).any())
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data-root", "split", "case", "official-dir", "holdout-case", "out"):
        parser.add_argument("--" + key, required=True, type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.official_dir.resolve()))
    import eval_offline
    import metrics

    torch.set_num_threads(2)
    split = read(args.split)
    rows = development_cases(split)["ceramic_wafer"]
    if rows != read(args.case / "selection.json"):
        raise ValueError("Development manifest mismatch")
    args.out.mkdir(parents=True, exist_ok=False)
    normal = training_images(args.data_root, "ceramic_wafer")
    model, digest = load_validated_model(args.case, normal, TiledPatchCoreNormalFeatureModel)
    original = model.bank
    result = {"checkpoint_sha256": digest, "split_sha256": sha256(args.split.read_bytes()).hexdigest(),
              "original_entries": len(original), "added_per_method": len(normal), "examples": examples(args, rows)}
    write(args.out / "region.json", inspect_region(rows, args.case / "pred", eval_offline, args.data_root))
    added = mine(model, normal)
    torch.save(added, args.out / "extra_descriptors.pt")
    result["distance_on_normal_development"] = diagnose(model, original, added, rows, args.data_root)
    write(args.out / "diagnostics.json", result)
    print(result["distance_on_normal_development"], flush=True)
    dev = compare_split(args, rows, model, original, added, args.case / "pred", eval_offline, metrics.precision_recall_curve)
    prior = read(args.case / "evaluation/result.json")["result"]
    if any(abs(dev["tiled"][k] - prior[k]) > 1e-10 for k in ("pixel_ap", "pixel_f1")):
        raise ValueError("Development control drifted")
    result["development"] = dev
    write(args.out / "result.json", result)
    qualified = {name: extra for name, extra in added.items()
                 if all(dev[name][k] > dev["tiled"][k] for k in ("pixel_ap", "pixel_f1"))
                 and dev[name]["small_mean_top1pct_recall"] >= dev["tiled"]["small_mean_top1pct_recall"]}
    if qualified:
        hold = [{**r, "id": sha256(r["image"].encode()).hexdigest()[:20]}
                for r in split["holdout"] if r["category"] == "ceramic_wafer"]
        if hold != read(args.holdout_case / "selection.json"):
            raise ValueError("Holdout manifest mismatch")
        result["holdout"] = compare_split(args, hold, model, original, qualified, args.holdout_case / "input/pred",
                                          eval_offline, metrics.precision_recall_curve)
        prior = read(args.holdout_case / "evaluation/result.json")["result"]
        if any(abs(result["holdout"]["tiled"][k] - prior[k]) > 1e-10 for k in ("pixel_ap", "pixel_f1")):
            raise ValueError("Holdout control drifted")
        write(args.out / "result.json", result)


if __name__ == "__main__":
    main()
