"""Fit a normal-position reference and evaluate a single tiled-heatmap correction for ceramic wafers."""

import argparse
from hashlib import sha256
from pathlib import Path
import sys

import cv2
import numpy as np
import torch
from PIL import Image

from baseline import TiledPatchCoreNormalFeatureModel, load_pretrained
from compare_patchcore import read
from evaluate_tiled_full_development import development_cases, pr_metrics, write
from omni_ad import load_rgb, training_images


def fit_reference(args):
    paths = training_images(args.data_root, "ceramic_wafer")
    if len(paths) != 144:
        raise ValueError("Expected the 144 normal ceramic training images")
    # Split by a reproducible hash so adjacent filenames do not form separate batches.
    paths.sort(key=lambda p: sha256(p.name.encode()).digest())
    maps = []
    for fold in range(2):
        train, calibration = paths[fold::2], paths[1-fold::2]
        model = TiledPatchCoreNormalFeatureModel(256)
        load_pretrained(model, args.weights)
        model.fit(load_rgb(p) for p in train)
        for path in calibration:
            _, amap = model.predict(load_rgb(path))
            maps.append(cv2.resize(amap, (64, 64), interpolation=cv2.INTER_AREA))
        print(f"Calibrated fold {fold + 1}: {len(calibration)} normal maps", flush=True)
    return np.median(np.stack(maps), axis=0)


def corrected_heatmap(raw, reference):
    height, width = raw.shape
    bias = cv2.resize(reference - np.median(reference), (width, height), interpolation=cv2.INTER_LINEAR)
    # Monotone rescaling of the residual to [0,1], without clipping peaks.
    return (raw - bias + 1.0) / 3.0


def evaluate(args, reference, rows, pred_dir, evaluator, curve, corrected, predict_map=None):
    index = read(pred_dir / "pred.json")
    if set(index) != {f"test/{row['id']}.png" for row in rows}:
        raise ValueError("Prediction manifest differs from evaluation split")

    def aligned(row):
        pred = index[f"test/{row['id']}.png"]
        raw = (np.load(pred_dir / pred["anomaly_map"], mmap_mode="r") if predict_map is None else predict_map(row))
        with Image.open(args.data_root / row["image"]) as image:
            width, height = image.size
        if raw.shape != (height, width):
            raise ValueError(f"Misaligned map for {row['id']}")
        shape = evaluator.target_size(height, width, 512)
        if corrected:
            amap = evaluator._resize_amap(corrected_heatmap(raw, reference), *shape)
        else:
            amap = evaluator._resize_amap(raw, *shape)
        if row["label"]:
            mask = evaluator.load_gt_mask(str(args.data_root / row["mask"]))
            if mask.shape != raw.shape:
                raise ValueError(f"Misaligned mask for {row['id']}")
            mask = evaluator._resize_mask(mask, *shape)
        else:
            mask = np.zeros(shape, dtype=np.uint8)
        return amap, mask

    return score_aligned_maps(rows, aligned, curve)


def score_aligned_maps(rows, aligned, curve):
    masks, maps, diagnostic = [], [], []
    normal_indices = []
    for row in rows:
        amap, mask = aligned(row)
        if not row["label"]:
            normal_indices.append(len(maps))
        values, gt = amap.ravel(), mask.ravel()
        if row["label"]:
            if not gt.any():
                raise ValueError(f"Empty resized defect for {row['id']}")
            k = max(1, len(gt) // 100)
            top = np.argpartition(values, -k)[-k:]
            diagnostic.append((gt.mean(), row["id"], gt[top].sum()/gt.sum(), bool(gt[values == values.max()].any())))
        masks.append(gt)
        maps.append(values)
    positive_scores = np.concatenate([m[g.astype(bool)] for m, g in zip(maps, masks) if g.any()])
    threshold = np.sort(positive_scores)[len(positive_scores) - int(np.ceil(0.70 * len(positive_scores)))]
    normal_fp = sum(np.count_nonzero(maps[i] >= threshold) for i in normal_indices)
    normal_px = sum(maps[i].size for i in normal_indices)
    positives = int(len(positive_scores))
    gt, scores = np.concatenate(masks), np.concatenate(maps)
    del masks, maps
    ap, f1 = pr_metrics(gt, scores, curve)
    small = sorted(diagnostic)[:max(1, int(np.ceil(len(diagnostic)/4)))]
    return {"images": len(rows), "normal_images": len(normal_indices), "crack_images": len(diagnostic),
            "pixel_ap": ap, "pixel_f1": f1, "positive_pixels": positives,
            "peak_hits": sum(int(r[3]) for r in diagnostic),
            "mean_top1pct_recall": float(np.mean([r[2] for r in diagnostic])),
            "small_crack_images": len(small), "small_crack_ids": [r[1] for r in small],
            "small_mean_top1pct_recall": float(np.mean([r[2] for r in small])),
            "normal_pixel_fpr_at_70pct_recall": normal_fp/normal_px}


def plot_normal_hotspots(reference, rows, pred_dir, evaluator, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    frequency = np.zeros((2, 64, 64), dtype=np.float64)
    index = read(pred_dir / "pred.json")
    normal = [row for row in rows if not row["label"]]
    for row in normal:
        raw = np.load(pred_dir / index[f"test/{row['id']}.png"]["anomaly_map"], mmap_mode="r")
        shape = evaluator.target_size(*raw.shape, 512)
        for i, heat in enumerate((raw, corrected_heatmap(raw, reference))):
            values = evaluator._resize_amap(heat, *shape).ravel()
            n = max(1, values.size // 100)
            flags = np.zeros(values.size, dtype=np.float32)
            flags[np.argpartition(values, -n)[-n:]] = 1
            frequency[i] += cv2.resize(flags.reshape(shape), (64, 64), interpolation=cv2.INTER_AREA)
    frequency *= 100 / len(normal)
    hot = reference >= np.quantile(reference, 0.9)
    shares = [float(f[hot].sum()/f.sum()) for f in frequency]
    write(out / "normal_hotspots.json", {"normal_development_images": len(normal),
          "normal_high_reference_area_fraction": float(hot.mean()),
          "top_1pct_fraction_in_high_reference_area": dict(zip(("tiled", "position_corrected"), shares))})
    plt.rcParams["font.family"] = "Microsoft YaHei"
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), layout="constrained")
    titles = ("正常训练图的参考分数", "校正前 · 正常图高分区", "校正后 · 正常图高分区")
    for i, (axis, title) in enumerate(zip(axes, titles)):
        if i == 0:
            im = axis.imshow(reference, cmap="viridis", interpolation="nearest")
            fig.colorbar(im, ax=axis, shrink=0.68, label="异常分数")
        else:
            im = axis.imshow(frequency[i-1], cmap="magma", vmin=0, vmax=frequency.max(), interpolation="nearest")
            if i == 2:
                fig.colorbar(im, ax=axis, shrink=0.68, label="进入前 1% 的频率（%）")
        axis.set_title(title)
        axis.set_axis_off()
    fig.savefig(out / "normal_hotspots.png", dpi=150)
    plt.close(fig)


def verify_holdout(args, reference, dev, evaluator, curve):
    keys = ("pixel_ap", "pixel_f1", "small_mean_top1pct_recall")
    if not all(dev["position_corrected"][k] > dev["tiled"][k] for k in keys):
        print("Development gate not met; stopping before holdout", flush=True)
        return
    rows = [{**r, "id": sha256(r["image"].encode()).hexdigest()[:20]} for r in read(args.split)["holdout"]
            if r["category"] == "ceramic_wafer"]
    if len(rows) != 29 or rows != read(args.holdout_case / "selection.json"):
        raise ValueError("Unexpected ceramic holdout split")
    results = {}
    for method in ("tiled", "position_corrected"):
        results[method] = evaluate(args, reference, rows, args.holdout_case / "input/pred", evaluator, curve,
                                   method == "position_corrected")
    prior = read(args.holdout_case / "evaluation/result.json")["result"]
    if any(abs(prior[k] - results["tiled"][k]) > 1e-10 for k in ("pixel_ap", "pixel_f1")):
        raise ValueError("Holdout control metrics differ from the verified tiled model")
    write(args.out / "holdout.json", {"methods": results})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data-root", "weights", "official-dir", "split", "case", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--holdout-case", type=Path, help="Verify the fixed correction if all three development checks improve")
    args = parser.parse_args()
    sys.path.insert(0, str(args.official_dir.resolve()))
    import eval_offline
    import metrics

    torch.set_num_threads(2)
    args.out.mkdir(parents=True, exist_ok=False)
    rows = development_cases(read(args.split))["ceramic_wafer"]
    if rows != read(args.case / "selection.json"):
        raise ValueError("Unexpected ceramic development split")
    reference = fit_reference(args)
    np.save(args.out / "normal_median_64.npy", reference, allow_pickle=False)
    result = {"split_sha256": sha256(args.split.read_bytes()).hexdigest(), "normal_calibration_images": 144,
              "folds": 2, "reference_grid": [64, 64], "methods": {}}
    for method in ("tiled", "position_corrected"):
        record = evaluate(args, reference, rows, args.case / "pred", eval_offline, metrics.precision_recall_curve,
                          method == "position_corrected")
        result["methods"][method] = record
        print(method, {k: v for k, v in record.items() if k != "small_crack_ids"}, flush=True)
    prior = read(args.case / "evaluation/result.json")["result"]
    if any(abs(prior[k] - result["methods"]["tiled"][k]) > 1e-10 for k in ("pixel_ap", "pixel_f1")):
        raise ValueError("Tiled control does not reproduce official evaluation")
    write(args.out / "development.json", result)
    plot_normal_hotspots(reference, rows, args.case / "pred", eval_offline, args.out)
    if args.holdout_case:
        verify_holdout(args, reference, result["methods"], eval_offline, metrics.precision_recall_curve)


if __name__ == "__main__":
    main()
