"""Evaluate the five contest metrics per product on the fixed development split."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
from skimage.measure import label
from sklearn.metrics import average_precision_score
import torch

from vit_ad import Detector


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def weighted_score(macro):
    return (13 * (macro["pixel_ap"] + macro["pixel_f1"])
            + 9 * (macro["image_ap"] + macro["image_f1"]) + 6 * macro["pixel_aupro"]) / 50


def pixel_metrics(fields, masks, official):
    """Exact PR at positive thresholds and region recall at the official 200 thresholds."""
    positives = np.concatenate([field[mask] for field, mask in zip(fields, masks)])
    negatives = np.concatenate([field[~mask] for field, mask in zip(fields, masks)])
    if not len(positives) or not len(negatives):
        raise ValueError("Pixel scoring needs both positive and negative pixels")
    positives.sort()
    negatives.sort()
    thresholds, first, counts = np.unique(positives, return_index=True, return_counts=True)
    tp = len(positives) - first
    fp = len(negatives) - np.searchsorted(negatives, thresholds, side="left")
    precision = tp / (tp + fp)
    recall = tp / len(positives)
    ap = float(np.dot(counts / len(positives), precision))
    f1 = float(np.max(2 * precision * recall / (precision + recall + 1e-7)))

    low = min(positives[0], negatives[0])
    high = max(positives[-1], negatives[-1])
    cuts = np.arange(low, high, (high - low) / 200)
    # Official PRO counts pixels strictly above each threshold, then averages over regions.
    fpr = (len(negatives) - np.searchsorted(negatives, cuts, side="right")) / len(negatives)
    pro = np.zeros(len(cuts))
    regions = 0
    from scipy.ndimage import find_objects
    for field, mask in zip(fields, masks):
        ids = label(mask, connectivity=2)
        for j, box in enumerate(find_objects(ids), start=1):
            scores = np.sort(field[box][ids[box] == j])
            pro += (len(scores) - np.searchsorted(scores, cuts, side="right")) / len(scores)
            regions += 1
    rows = [{"fpr": x, "px-aupro": y, "threshold": t} for x, y, t in zip(fpr, pro / regions, cuts)]
    return dict(pixel_ap=ap, pixel_f1=f1, pixel_aupro=float(official.M._pro_postprocess(rows)))


def score_product(args, detector, paths, official):
    fields, masks, images, labels = [], [], [], []
    for relative in paths:
        product, split, defect, filename = Path(relative).parts
        if split != "test":
            raise ValueError(f"Unexpected development path: {relative}")
        start = time.perf_counter()
        with Image.open(args.data / relative) as image:
            score, raw = detector.predict(image)
            width, height = image.size
        ms = (time.perf_counter() - start) * 1000
        if raw.shape != (height, width) or not np.isfinite(score) or not np.isfinite(raw).all():
            raise ValueError(f"Invalid prediction: {relative}")
        images.append(dict(image=relative, score=score, ms=ms))
        size = official.target_size(height, width, 512)
        fields.append(official._resize_amap(raw, *size) if raw.shape != size else raw.astype(np.float64))
        anomalous = defect != "good"
        labels.append(anomalous)
        if anomalous:
            name = args.data / product / "ground_truth" / defect / filename
            mask = official.load_gt_mask(str(name))
            if mask.shape != (height, width) or not mask.any():
                raise ValueError(f"Invalid mask: {name}")
            mask = official._resize_mask(mask, *size) if mask.shape != size else mask
            masks.append(mask.astype(bool))
        else:
            masks.append(np.zeros(size, dtype=bool))
    scores = [item["score"] for item in images]
    result = pixel_metrics(fields, masks, official)
    result.update(image_ap=float(average_precision_score(labels, scores)), image_f1=official.M.f1_score_max(labels, scores))
    if not all(np.isfinite(v) for v in result.values()):
        raise ValueError("Non-finite metrics")
    return dict(n=len(images), result=result, images=images)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--manifest", type=Path, default=Path(__file__).with_name("development.json"))
    p.add_argument("--official-dir", type=Path, default=Path(__file__).resolve().parents[2] / "赛事资料" / "官方离线评测脚本")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = p.parse_args()
    sys.path.insert(0, str(args.official_dir.resolve()))
    import eval_offline as official
    torch.set_num_threads(4)
    detector = Detector(args.model, args.device)
    manifest = json.loads(args.manifest.read_text())
    if len(manifest) != len(set(manifest)):
        raise ValueError("Duplicate development paths")
    grouped = defaultdict(list)
    for relative in manifest:
        grouped[Path(relative).parts[0]].append(relative)
    args.out.mkdir(parents=True, exist_ok=False)
    results, timings = {}, []
    for name, paths in grouped.items():
        record = score_product(args, detector, paths, official)
        (args.out / f"{name}.json").write_text(json.dumps(record, ensure_ascii=False, allow_nan=False))
        timings.extend(row["ms"] for row in record["images"])
        results[name] = record["result"]
        print(name, record["n"], {k: round(v, 4) for k, v in results[name].items()}, flush=True)
    macro = {k: float(np.mean([r[k] for r in results.values()])) for k in next(iter(results.values()))}
    summary = dict(model=args.model.name, model_sha256=file_sha256(args.model),
                   manifest_sha256=file_sha256(args.manifest), images=len(timings),
                   categories=len(results), macro=macro, local_weighted=weighted_score(macro),
                   per_category=results, inference_device=args.device,
                   latency_ms=dict(median=float(np.median(timings)), p95=float(np.percentile(timings,95)),
                                   max=max(timings), over_100=sum(v>100 for v in timings)),
                   timing="batch 1; decode to original heatmap and scalar score; excludes contours and output writes")
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
