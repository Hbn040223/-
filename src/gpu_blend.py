"""Reconstruct the two-scale 43.19% reference from a compact frozen checkpoint."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import mean
import sys
import time

import cv2
import numpy as np
import torch

from baseline import NormalFeatureModel
from dino_patchcore import DinoFullWithResNetScore, DinoTilesWithResNetScore, DinoPatchCore
from dino_patch_encoder import PatchEncoder
from dino_local_study import digest, pixel_pr
from evaluate_tiled_full_development import write, pr_metrics
from omni_ad import load_rgb


def options():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project", type=Path, default=Path("../../.."))
    p.add_argument("--bundle", type=Path, default=Path("blend.pt"))
    p.add_argument("--out", type=Path, default=Path("reference"))
    p.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    return p


def inputs(args):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    if args.device == "cuda":
        assert torch.cuda.is_available()
        torch.cuda.set_per_process_memory_fraction(0.10, 0)
        print("GPU", os.getenv("CUDA_VISIBLE_DEVICES"), torch.cuda.get_device_name(), flush=True)
    sys.path.insert(0, str((args.project / "赛事资料/官方离线评测脚本").resolve()))
    import eval_offline
    data = args.project / "runs/stage4/full30_v1/Omni-AD-30-release"
    split = args.project / "项目记录/第二阶段/验证划分.json"
    bundle = torch.load(args.bundle, map_location="cpu", weights_only=True)
    if digest(split) != bundle["split"]:
        raise ValueError("Split changed")
    groups = {}
    for part, n in (("development", 1760), ("holdout", 448)):
        groups[part] = defaultdict(list)
        rows = json.loads(split.read_text(encoding="utf-8"))[part]
        assert len(rows) == n
        for row in rows:
            groups[part][row["category"]].append(row)
    assert groups["holdout"].keys() == bundle["products"].keys() and len(bundle["products"]) == 29
    return bundle, groups, data, eval_offline


def dino_encoder(bundle, edge, device):
    encoder = PatchEncoder("dinov2_small", long_edge=edge)
    encoder.load_state_dict({k: bundle["encoders"]["localizer.encoder."+k] for k in encoder.state_dict()})
    return encoder.eval().requires_grad_(False).to(device)


class Reference:
    def __init__(self, bundle, cat, device):
        ck = bundle["products"][cat]
        cls = {c.feature_mode: c for c in (NormalFeatureModel, DinoTilesWithResNetScore, DinoFullWithResNetScore)}
        model_type = cls[ck.get("feature_mode", "layer2")]
        self.base = model_type(256) if model_type is NormalFeatureModel else model_type(256, ck["dark_scale"])
        params = ck["state_dict"] | {k:v for k,v in bundle["encoders"].items() if k in self.base.state_dict()}
        self.base.load_state_dict(params, strict=True)
        self.base.eval().to(device)
        self.extra = None
        if "extra" in ck:
            self.extra = DinoPatchCore(dino_encoder(bundle, 336, device), True).to(device)
            self.extra.bank.copy_(ck["extra"]["bank"])
            self.extra.normal_scale.copy_(ck["extra"]["scale"])

    @torch.inference_mode()
    def predict(self, image):
        score, heat = self.base.predict(image)
        if self.extra is not None:
            heat = (heat + self.extra.predict(image)[1]) * np.float32(.5)
        return score, heat


def truth(ev, data, row, shape):
    size = ev.target_size(*shape, 512)
    if not row["label"]:
        return np.zeros(size, dtype=bool)
    mask = ev.load_gt_mask(str(data / row["mask"]))
    if mask.shape != shape:
        raise ValueError("Misaligned mask")
    return (ev._resize_mask(mask, *size) if size != shape else mask).astype(bool)


def resize(ev, heat, size):
    if not np.isfinite(heat).all() or heat.min() < 0 or heat.max() > 1:
        raise ValueError("Invalid prediction")
    return ev._resize_amap(heat, *size) if size != heat.shape else heat.astype(np.float64)


@torch.inference_mode()
def main():
    args = options().parse_args()
    print("Starting reference", torch.__version__, flush=True)
    bundle, groups, data, ev = inputs(args)
    from sklearn.metrics import precision_recall_curve
    args.out.mkdir(exist_ok=True, parents=True)
    result = {}
    spec = dict(bundle=digest(args.bundle), code=digest(Path(__file__)), split=bundle["split"], device=args.device)
    for n, (cat, rows) in enumerate(sorted(groups["holdout"].items(), key=lambda r:len(r[1])),1):
        output = args.out / (cat+".json")
        if output.exists():
            record = json.loads(output.read_text())
            assert record["config"] == spec and record["images"] == len(rows)
        else:
            start = time.perf_counter()
            model = Reference(bundle, cat, args.device)
            masks, heats, scores = [], [], []
            for row in rows:
                image = load_rgb(data / row["image"])
                score, heat = model.predict(image)
                assert heat.shape == (image.height, image.width)
                mask = truth(ev, data, row, heat.shape)
                masks.append(mask)
                heats.append(resize(ev, heat, mask.shape))
                scores.append(score)
            metrics = pixel_pr(masks, heats)
            metrics["image_ap"],metrics["image_f1"] = pr_metrics([r["label"] for r in rows], scores, precision_recall_curve)
            record = dict(config=spec, images=len(rows), metrics=metrics, seconds=time.perf_counter()-start)
            write(output,record)
            del model, heats, masks
        result[cat] = record
        print(n,cat,len(rows),round(record["metrics"]["pixel_ap"]*100,3), round(record["seconds"],1),flush=True)
    macro = {k:mean(v["metrics"][k] for v in result.values()) for k in metrics_keys()}
    report = dict(config=spec, categories=result, macro=macro, images=sum(x["images"] for x in result.values()),
                  peak_mib=torch.cuda.max_memory_allocated()/2**20 if args.device=="cuda" else None)
    write(args.out / "summary.json", report)
    print("reference", macro, flush=True)


def metrics_keys():
    return ("pixel_ap","pixel_f1","image_ap","image_f1")


if __name__ == "__main__":
    main()
