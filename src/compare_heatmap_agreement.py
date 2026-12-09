"""Compare tiled localization with the geometric mean of full-image and tiled heatmaps on development images."""

import argparse
from pathlib import Path
import sys

import numpy as np

from compare_patchcore import read
from evaluate_tiled_full_development import development_cases, find_case, pr_metrics, write


def compare(category, rows, args, evaluator, curve):
    folders = [find_case(roots, category) for roots in (args.baseline, args.tiles)]
    if any(folder is None or read(folder / "selection.json") != rows for folder in folders):
        raise ValueError(f"Different development inputs for {category}")
    indexes = [read(folder / "pred/pred.json") for folder in folders]
    cached = read(folders[1] / "evaluation/result.json")
    if cached["meta"]["n_matched"] != len(rows) or cached["config"]["resize_long_edge"] != 512:
        raise ValueError(f"Different tiled evaluation for {category}")
    masks, scores, diagnostics = [], [], []
    for row in rows:
        key = "test/" + row["id"] + ".png"
        full, tiled = [np.load(folder / "pred" / index[key]["anomaly_map"], mmap_mode="r")
                       for folder, index in zip(folders, indexes)]
        if full.shape != tiled.shape:
            raise ValueError(f"Different heatmap shapes for {key}")
        shape = evaluator.target_size(*full.shape, 512)
        combined = np.sqrt(full * tiled)
        scores.append(evaluator._resize_amap(combined, *shape).ravel())
        if row["label"]:
            mask = evaluator.load_gt_mask(str(args.data_root / row["mask"]))
            if mask.shape != full.shape:
                raise ValueError(f"Misaligned mask for {key}")
            mask = evaluator._resize_mask(mask, *shape)
        else:
            mask = np.zeros(shape, dtype=np.uint8)
        masks.append(mask.ravel())
        if mask.any():
            diagnostic = {"id": row["id"]}
            for method, grid in (("full", full), ("tiled", tiled), ("agreement", combined)):
                values = evaluator._resize_amap(grid, *shape).ravel()
                count = max(1, values.size // 100)
                top = np.argpartition(values, -count)[-count:]
                diagnostic[method] = {"peak_hit": bool(mask.ravel()[values == values.max()].any()),
                                      "recall_top_1pct": float(mask.ravel()[top].sum() / mask.sum())}
            diagnostics.append(diagnostic)
    mask_values, heat_values = np.concatenate(masks), np.concatenate(scores)
    del masks, scores
    ap, f1 = pr_metrics(mask_values, heat_values, curve)
    result = {"development_images": len(rows), "abnormal_images": sum(row["label"] for row in rows),
              "nonempty_masks_at_512": len(diagnostics),
              "tiled": {k: cached["result"][k] for k in ("pixel_ap", "pixel_f1")},
              "agreement": {"pixel_ap": ap, "pixel_f1": f1}}
    for method in ("full", "tiled", "agreement"):
        result.setdefault(method, {}).update(
            peak_hits=sum(row[method]["peak_hit"] for row in diagnostics),
            mean_recall_top_1pct=float(np.mean([row[method]["recall_top_1pct"] for row in diagnostics])))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data-root", "split", "official-dir", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    for key in ("baseline", "tiles"):
        parser.add_argument("--" + key, type=Path, nargs="+", required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    sys.path.insert(0, str(args.official_dir.resolve()))
    import eval_offline
    import metrics

    cases = development_cases(read(args.split))
    results = {}
    for category in ("infusion_bottle_bottom5", "ceramic_wafer"):
        results[category] = compare(category, cases[category], args, eval_offline, metrics.precision_recall_curve)
        print(category, results[category], flush=True)
    write(args.out, results)


if __name__ == "__main__":
    main()
