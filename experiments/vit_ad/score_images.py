"""Collect image scores on the fixed development set, then compute macro AP and F1."""
import argparse
from collections import defaultdict
from pathlib import Path
import json
import time

import numpy as np
from PIL import Image
import torch

from vit_ad import Detector


def collect(args):
    torch.set_num_threads(4)
    detector = Detector(args.model, args.device)
    records = []
    for relative in json.loads(args.manifest.read_text()):
        start = time.perf_counter()
        with Image.open(args.data / relative) as image:
            score, _ = detector.predict(image)
        records.append(dict(image=relative, score=score, ms=1000 * (time.perf_counter() - start)))
    return dict(device=args.device, timing="decode to original heatmap, without contour extraction or output writes",
                images=records)


def summarize(args):
    from sklearn.metrics import average_precision_score, precision_recall_curve
    records = json.loads(args.scores.read_text())
    grouped = defaultdict(list)
    for row in records["images"]:
        category, _, defect, _ = Path(row["image"]).parts
        grouped[category].append((defect != "good", row["score"]))
    metrics = {}
    for category, rows in sorted(grouped.items()):
        y, scores = zip(*rows)
        if len(set(y)) != 2:
            raise ValueError(f"Need both labels in {category}")
        precision, recall, _ = precision_recall_curve(y, scores)
        f1 = (2 * precision * recall) / (precision + recall + 1e-7)
        metrics[category] = dict(n=len(y), image_ap=float(average_precision_score(y, scores)),
                                 image_f1=float(f1[:-1].max()))
    return dict(n=len(records["images"]), categories=len(metrics),
                macro={k: float(np.mean([v[k] for v in metrics.values()])) for k in ("image_ap", "image_f1")},
                results=metrics)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="action", required=True)
    run = commands.add_parser("collect")
    run.add_argument("--data", required=True, type=Path)
    run.add_argument("--model", required=True, type=Path)
    run.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    run.add_argument("--manifest", type=Path, default=Path(__file__).with_name("development.json"))
    score = commands.add_parser("summarize")
    score.add_argument("--scores", type=Path, required=True)
    for cmd in (run, score):
        cmd.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        p.error("Choose a new result path")
    result = collect(args) if args.action == "collect" else summarize(args)
    with args.out.open("x") as f:
        json.dump(result, f, indent=2, ensure_ascii=False, allow_nan=False)
