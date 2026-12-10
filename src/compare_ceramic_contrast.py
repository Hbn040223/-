"""Test local dark-line and red-line contrast with a frozen tiled ceramic feature bank."""

import argparse
from hashlib import sha256
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
import torch

from baseline import TiledPatchCoreNormalFeatureModel, TiledPatchCoreWithStatisticalImageScore, load_model
from calibrate_ceramic_positions import score_aligned_maps
from compare_patchcore import read
from evaluate_tiled_full_development import development_cases, write
from omni_ad import load_rgb, training_images
from validate_tiled_holdout import load_validated_model


def line_contrast(image):
    width, height = image.size
    scale = 1024 / max(width, height)
    rgb = cv2.resize(np.asarray(image), (max(1, round(width*scale)), max(1, round(height*scale))),
                     interpolation=cv2.INTER_AREA).astype(np.float32)
    rgb = cv2.GaussianBlur(rgb, (3, 3), 0.8)
    dark = -cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    red = rgb[:, :, 0] - (rgb[:, :, 1] + rgb[:, :, 2]) / 2
    channels = np.stack((dark, red), axis=-1)
    h, w = dark.shape
    padded = cv2.copyMakeBorder(channels, 8, 8, 8, 8, cv2.BORDER_REPLICATE)
    response = np.zeros_like(channels)
    for radius in (4, 8):
        diagonal = round(radius / np.sqrt(2))
        for dy, dx in ((0, radius), (radius, 0), (diagonal, diagonal), (diagonal, -diagonal)):
            first = padded[8+dy:8+dy+h, 8+dx:8+dx+w]
            second = padded[8-dy:8-dy+h, 8-dx:8-dx+w]
            np.maximum(response, channels - np.maximum(first, second), out=response)
    return response


def weight_heat(base, signal, scale):
    weight = 0.25 + 0.75 * signal / (signal + scale)
    return base * cv2.resize(weight, (base.shape[1], base.shape[0]), interpolation=cv2.INTER_LINEAR)


def measure(args, rows, model, scales, evaluator, curve, split_name, variants):
    folder = args.out / split_name
    folder.mkdir()
    for i, row in enumerate(rows, 1):
        image = load_rgb(args.data_root / row["image"])
        w, h = image.size
        shape = evaluator.target_size(h, w, 512)
        _, base = model.predict(image)
        cue = line_contrast(image)
        for name in variants:
            heat = base
            if name != "bank":
                signal = cue[:, :, ("dark", "red").index(name)]
                heat = weight_heat(base, signal, scales[name])
            np.save(folder / f"{row['id']}_{name}.npy", evaluator._resize_amap(heat, *shape), allow_pickle=False)
        if row["label"]:
            mask = evaluator.load_gt_mask(str(args.data_root / row["mask"]))
            if mask.shape != (h, w):
                raise ValueError("Misaligned defect mask")
            mask = evaluator._resize_mask(mask, *shape)
        else:
            mask = np.zeros(shape, dtype=np.uint8)
        np.save(folder / f"{row['id']}_mask.npy", mask, allow_pickle=False)
        if i % 25 == 0:
            print(split_name, i, "/", len(rows), flush=True)
    result = {}
    for name in variants:
        def aligned(row):
            return tuple(np.load(folder / f"{row['id']}_{suffix}.npy", mmap_mode="r") for suffix in (name, "mask"))
        result[name] = score_aligned_maps(rows, aligned, curve)
        print(split_name, name, {k:result[name][k] for k in ("pixel_ap", "pixel_f1", "small_mean_top1pct_recall")},
              flush=True)
    return result


def check_control(current, prior):
    if (current["small_crack_ids"] != prior["small_crack_ids"] or
            any(abs(current[k] - prior[k]) > 1e-10 for k in current if k != "small_crack_ids")):
        raise ValueError("Targeted-bank control failed to reproduce")


def verify_dark(args, result):
    folder = args.verify_case
    model = load_model(folder / "model/output.bin")
    if type(model) is not TiledPatchCoreWithStatisticalImageScore:
        raise ValueError("Expected the integrated ceramic checkpoint")
    extra = args.bank_run / "extra_descriptors.pt"
    if sha256(extra.read_bytes()).hexdigest() != result["extra_sha256"]:
        raise ValueError("Different normal bank")
    model.bank = torch.cat((model.bank, torch.load(extra, map_location="cpu", weights_only=True)["targeted"]))
    pred = args.out / "official_predictions"
    pred.mkdir()
    prior = read(folder / "input/pred/pred.json")
    scores = {}
    for path in sorted((folder / "input/imgs").glob("*.png")):
        image = load_rgb(path)
        score, base = model.predict(image)
        name = "test/" + path.name
        if score != prior[name]["anomaly_score"]:
            raise ValueError("Integrated image score changed")
        heat = weight_heat(base, line_contrast(image)[:, :, 0], result["normal_contrast_scales"]["dark"])
        map_name = path.stem + ".npy"
        np.save(pred / map_name, heat, allow_pickle=False)
        scores[name] = {"anomaly_score": score, "anomaly_map": map_name}
    if scores.keys() != prior.keys():
        raise ValueError("Missing integrated outputs")
    write(pred / "pred.json", scores)
    official = args.out / "official_dark"
    subprocess.run([sys.executable, str(Path(__file__).with_name("evaluate_offline.py")), "--data-root",
                    str(args.data_root), "--manifest", str(folder / "selection.json"), "--pred", str(pred),
                    "--official-dir", str(args.official_dir), "--out", str(official)], check=True)
    actual = read(official / "result.json")["result"]
    if any(abs(actual[k] - result["holdout"]["dark"][k]) > 1e-10 for k in ("pixel_ap", "pixel_f1")):
        raise ValueError("Official evaluation differs from the contrast experiment")


def normal_peaks(folder, variants):
    counts = dict.fromkeys(variants, 0)
    total = 0
    for mask_path in folder.glob("*_mask.npy"):
        if np.load(mask_path, mmap_mode="r").any():
            continue
        total += 1
        stem = mask_path.name.removesuffix("_mask.npy")
        for name in variants:
            values = np.load(folder / f"{stem}_{name}.npy", mmap_mode="r")
            yy, xx = np.nonzero(values == values.max())
            h, w = values.shape
            x, y = (xx + 0.5) / w, (yy + 0.5) / h
            counts[name] += int(((x <= 0.10) & (y >= 0.50) & (y <= 0.95)).any())
    return {"normal_images": total, "peak_in_lower_left_region": counts}


def plot_examples(out, root, examples):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = "Microsoft YaHei"
    fig, axes = plt.subplots(2, 4, figsize=(11, 5.6), layout="constrained")
    for row_axes, example in zip(axes, (examples[1], examples[4])):
        sample_id = sha256(example["image"].encode()).hexdigest()[:20]
        prefix = out / "development"
        mask = np.load(prefix / f"{sample_id}_mask.npy")
        h, w = mask.shape
        image = load_rgb(root / example["image"])
        rgb = cv2.resize(np.asarray(image), (w, h), interpolation=cv2.INTER_AREA)
        x = int(np.clip(round(example["x"] * w / image.width) - 50, 0, w - 100))
        y = int(np.clip(round(example["y"] * h / image.height) - 50, 0, h - 100))
        crop = np.s_[y:y+100, x:x+100]
        for ax, method in zip(row_axes, (None, "bank", "dark", "red")):
            ax.imshow(rgb[crop])
            if method:
                values = np.load(prefix / f"{sample_id}_{method}.npy").ravel()
                n = max(1, values.size // 100)
                selected = np.zeros(values.shape, dtype=bool)
                selected[np.argpartition(values, -n)[-n:]] = True
                overlay = np.zeros((100, 100, 4))
                overlay[..., :3] = (1.0, 0.50, 0.0)
                overlay[..., 3] = selected.reshape(h, w)[crop] * 0.65
                ax.imshow(overlay)
            if mask[crop].any():
                ax.contour(mask[crop], levels=[0.5], colors=["#45efbc"], linewidths=0.9)
            ax.set_axis_off()
        row_axes[0].set_title(("裂纹" if mask.any() else "正常") + " · " + Path(example["image"]).stem)
    for ax, title in zip(axes[0][1:], ("定向补库", "补库＋亮度对比", "补库＋红色对比")):
        ax.set_title(title)
    fig.suptitle("橙色为全图得分最高的 1% 像素，绿线为真实裂纹标注")
    fig.savefig(out / "examples.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data-root", "split", "case", "bank-run", "official-dir", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--verify-case", type=Path, help="Integrated holdout case for a full-resolution official check")
    args = parser.parse_args()
    sys.path.insert(0, str(args.official_dir.resolve()))
    import eval_offline
    import metrics

    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    split = read(args.split)
    prior = read(args.bank_run / "result.json")
    normal = training_images(args.data_root, "ceramic_wafer")
    model, digest = load_validated_model(args.case, normal, TiledPatchCoreNormalFeatureModel)
    split_hash = sha256(args.split.read_bytes()).hexdigest()
    if digest != prior["checkpoint_sha256"] or split_hash != prior["split_sha256"]:
        raise ValueError("Frozen bank source or split differs from prior experiment")
    extra_path = args.bank_run / "extra_descriptors.pt"
    added = torch.load(extra_path, map_location="cpu", weights_only=True)["targeted"]
    model.bank = torch.cat((model.bank, added))
    dev = development_cases(split)["ceramic_wafer"]
    if dev != read(args.case / "selection.json"):
        raise ValueError("Development samples differ")
    args.out.mkdir(parents=True, exist_ok=False)
    quantiles = [np.quantile(line_contrast(load_rgb(path)), 0.99, axis=(0, 1)) for path in normal]
    scales = dict(zip(("dark", "red"), np.maximum(1, np.median(quantiles, axis=0)).tolist()))
    result = {"checkpoint_sha256": digest, "extra_sha256": sha256(extra_path.read_bytes()).hexdigest(),
              "split_sha256": split_hash, "normal_images": len(normal), "normal_contrast_scales": scales}
    print("Normal calibration", scales, flush=True)
    dev_scores = measure(args, dev, model, scales, eval_offline, metrics.precision_recall_curve, "development",
                         ["bank", "dark", "red"])
    check_control(dev_scores["bank"], prior["development"]["targeted"])
    result["development"] = dev_scores
    write(args.out / "result.json", result)
    qualifying = [name for name in scales if all(dev_scores[name][k] > dev_scores["bank"][k]
                  for k in ("pixel_ap", "pixel_f1")) and
                  dev_scores[name]["small_mean_top1pct_recall"] >= dev_scores["bank"]["small_mean_top1pct_recall"]]
    if qualifying:
        hold = [{**r, "id": sha256(r["image"].encode()).hexdigest()[:20]}
                for r in split["holdout"] if r["category"] == "ceramic_wafer"]
        result["holdout"] = measure(args, hold, model, scales, eval_offline, metrics.precision_recall_curve,
                                    "holdout", ["bank", *qualifying])
        check_control(result["holdout"]["bank"], prior["holdout"]["targeted"])
        write(args.out / "result.json", result)
    write(args.out / "normal_peaks.json", {k: normal_peaks(args.out / k, result[k]) for k in
                                           ("development", "holdout") if k in result})
    plot_examples(args.out, args.data_root, prior["examples"])
    if args.verify_case and "dark" in result.get("holdout", {}):
        verify_dark(args, result)


if __name__ == "__main__":
    main()
