"""Identify recurring high scores and test a normal-only spatial correction for bottle bottoms."""

import argparse
from hashlib import sha256
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

from baseline import TiledPatchCoreNormalFeatureModel, TiledPatchCoreWithStatisticalImageScore, load_pretrained
from compare_bottle_dark_contrast import CATEGORY, evaluate_split, holdout_sensitivity
from compare_patchcore import read
from evaluate_tiled_full_development import development_cases, write
from omni_ad import load_rgb, training_images
from validate_tiled_holdout import load_validated_model


def normal_reference(paths, weights):
    paths = sorted(paths, key=lambda p: sha256(p.name.encode()).digest())
    grids = []
    for fold in (0, 1):
        model = TiledPatchCoreNormalFeatureModel(256)
        load_pretrained(model, weights)
        model.fit(load_rgb(p) for p in paths[fold::2])
        for path in paths[1-fold::2]:
            _, heat = model.predict(load_rgb(path))
            grid = cv2.resize(heat, (64, 64), interpolation=cv2.INTER_AREA)
            grids.append(grid - np.median(grid))
    reference = np.quantile(np.stack(grids), 0.90, axis=0).astype(np.float32)
    return np.maximum(reference - np.median(reference), 0)


def region_overlap(rows, pred, root, bias, evaluator):
    index = read(pred / "pred.json")
    normal_top = normal_hits = positives = positive_hits = 0
    hot_regions = []
    for row in rows:
        raw = np.load(pred / index[f"test/{row['id']}.png"]["anomaly_map"], mmap_mode="r")
        shape = evaluator.target_size(*raw.shape, 512)
        local = cv2.resize(bias, shape[::-1], interpolation=cv2.INTER_LINEAR)
        hot = local >= np.quantile(local, 0.90)
        hot_regions.append(float(hot.mean()))
        if row["label"]:
            mask = evaluator._resize_mask(evaluator.load_gt_mask(str(root / row["mask"])), *shape).astype(bool)
            positives += int(mask.sum())
            positive_hits += int(hot[mask].sum())
        else:
            heat = evaluator._resize_amap(raw, *shape).ravel()
            k = max(1, heat.size // 100)
            normal_hits += int(hot.ravel()[np.argpartition(heat, -k)[-k:]].sum())
            normal_top += k
    return {"hot_area_fraction": np.mean(hot_regions), "normal_top_hits": normal_hits, "normal_top_total": normal_top,
            "normal_top_fraction_in_hot_area": normal_hits/normal_top, "defect_hits": positive_hits,
            "defect_pixels": positives, "defect_fraction_in_hot_area": positive_hits/positives}


def plot_regions(args, rows, bias, evaluator):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = "Microsoft YaHei"
    fig, axes = plt.subplots(3, 3, figsize=(10, 8), layout="constrained")
    folders = [args.case / "pred", args.out / "development"]
    indexes = [read(p / "pred.json") for p in folders]
    for axes_row, (label, stem) in zip(axes, ((0, "021"), (0, "041"), (1, "005"))):
        row = next(r for r in rows if r["label"] == label and Path(r["image"]).stem == stem)
        image = load_rgb(args.data_root / row["image"])
        h, w = evaluator.target_size(image.height, image.width, 512)
        rgb = cv2.resize(np.asarray(image), (w, h), interpolation=cv2.INTER_AREA)
        ref = cv2.resize(bias, (w,h), interpolation=cv2.INTER_LINEAR)
        mask = (evaluator._resize_mask(evaluator.load_gt_mask(str(args.data_root / row["mask"])), h, w)
                if label else None)
        for i, ax in enumerate(axes_row):
            ax.imshow(rgb)
            if i == 0:
                ax.contour(ref >= np.quantile(ref, 0.9), levels=[0.5], colors=["#70beff"], linewidths=1)
            else:
                item = indexes[i-1][f"test/{row['id']}.png"]
                heat = evaluator._resize_amap(np.load(folders[i-1] / item["anomaly_map"], mmap_mode="r"), h, w)
                ax.contour(heat >= np.quantile(heat, 0.99), levels=[0.5], colors=["#ff7300"], linewidths=1.1)
            if mask is not None:
                ax.contour(mask, levels=[0.5], colors=["#32ff92"], linewidths=1.4)
            ax.set_xticks([])
            ax.set_yticks([])
        axes_row[0].set_ylabel(("异物" if label else "正常") + " " + stem)
    for ax, title in zip(axes[0], ("正常训练参考分数最高的 10% 区域", "原裁图 · 前 1% 高分区域", "校正后 · 前 1% 高分区域")):
        ax.set_title(title, fontsize=11)
    fig.suptitle("输液瓶底定位对照 · 绿色为异物标注")
    fig.savefig(args.out / "regions.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data-root", "split", "weights", "case", "integrated", "official-dir", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.official_dir.resolve()))
    import eval_offline
    import metrics

    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    normal = training_images(args.data_root, CATEGORY)
    model, digest = load_validated_model(args.integrated, normal, TiledPatchCoreWithStatisticalImageScore)
    split = read(args.split)
    dev = development_cases(split)[CATEGORY]
    hold = [{**r, "id": sha256(r["image"].encode()).hexdigest()[:20]}
            for r in split["holdout"] if r["category"] == CATEGORY]
    if len(dev) != 34 or len(hold) != 9 or {r["id"] for r in dev} & {r["id"] for r in hold}:
        raise ValueError("Unexpected bottle split")
    args.out.mkdir(parents=True, exist_ok=False)
    bias = normal_reference(normal, args.weights)
    np.save(args.out / "normal_bias.npy", bias, allow_pickle=False)

    def adjust(image, heat):
        local = cv2.resize(bias, image.size, interpolation=cv2.INTER_LINEAR)
        return (heat - local + 1) / 2

    result = {"category": CATEGORY, "checkpoint_sha256": digest, "split_sha256": sha256(args.split.read_bytes()).hexdigest(),
              "normal_images": len(normal), "reference_grid": [64, 64], "reference_quantile": 0.90, "overlap": {}}
    for tag, rows, source, pred in (("development", dev, args.case, args.case / "pred"),
                                    ("holdout", hold, args.integrated, args.integrated / "input/pred")):
        result["overlap"][tag] = region_overlap(rows, pred, args.data_root, bias, eval_offline)
        print(tag, result["overlap"][tag], flush=True)
        result[tag] = evaluate_split(args, rows, source, pred, model, adjust, "spatial", args.out / tag,
                                     eval_offline, metrics.precision_recall_curve)
        write(args.out / "result.json", result)
    result["holdout_omit_one_defect_image_pixel_ap"] = holdout_sensitivity(
        args, hold, args.integrated / "input/pred", args.out / "holdout", eval_offline, metrics.precision_recall_curve,
        method="spatial")
    write(args.out / "result.json", result)
    plot_regions(args, dev, bias, eval_offline)


if __name__ == "__main__":
    main()
