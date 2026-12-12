"""Paired DINOv2 layer and tile-size ablation using only normal images for fitting."""
import argparse
from hashlib import sha256
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from baseline import line_contrast, weight_heat
from compare_dino_patchcore import SPLIT_HASH
from compare_patchcore import read
from dino_patch_encoder import DINO_HASH, PatchEncoder
from dino_patchcore import DinoPatchCore
from evaluate_tiled_full_development import development_cases, write
from omni_ad import load_rgb, training_images


LAYERS = {"pair": (6, 12), "fusion": (3, 6, 9, 12)}
PILOT = ["capacitor1", "led", "infusion_bottle_bottom5", "nameplate7", "remote_control"]
CERAMIC_SCALE = 2.1984477043151855


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


class LocalModel(DinoPatchCore):
    def __init__(self, encoder, variant, tiled=True):
        self.layers = LAYERS[variant]
        self.descriptor_channels = 384 * len(self.layers)
        super().__init__(encoder, tiled)
        self.image_size = encoder.long_edge
        self.cached = None

    def encode(self, image):
        fields, (h, w), (rh, rw) = (next(self.cached) if self.cached is not None
                                     else self.encoder.extract_layers(image, self.layers))
        tokens = F.normalize(torch.cat([fields[i] for i in self.layers], dim=-1), dim=-1)
        return tokens.T.reshape(1, -1, h, w), (rw, rh)

    def predict_cached(self, image, fields):
        self.cached = iter(fields)
        try:
            _, heat = self.predict(image)
            if next(self.cached, None) is not None:
                raise ValueError("Crop/token count mismatch")
            return heat
        finally:
            self.cached = None


def extract(models, image):
    model = next(iter(models.values()))
    taps = sorted(set().union(*(m.layers for m in models.values())))
    return [model.encoder.extract_layers(crop, taps) for crop in model.training_crops(image)]


def fit(models, paths):
    # Identical sampled positions for each layer set. Each bank gets its own greedy coreset.
    rng = torch.Generator().manual_seed(0)
    points = {key: [] for key in models}
    origins = []
    for n, path in enumerate(paths, 1):
        for fields, _, _ in extract(models, load_rgb(path)):
            ids = torch.randperm(len(fields[6]), generator=rng)[:64]
            origins.extend([n-1] * len(ids))
            for key, model in models.items():
                sample = torch.cat([fields[i][ids] for i in model.layers], dim=-1)
                points[key].append(F.normalize(sample, dim=-1))
        if n % 50 == 0:
            print("train", n, "/", len(paths), flush=True)
    if len(paths) < 2:
        raise ValueError("Need multiple normal training images")
    for key, model in models.items():
        generator = torch.Generator().set_state(rng.get_state())
        model.fit_sampled_bank(torch.cat(points.pop(key)), origins, generator)


def pixel_pr(masks, maps):
    """Only thresholds containing a positive can raise recall or maximize F1.

    Count all pixels at or above those thresholds in chunks, including every tie.
    Avoid materializing a PR curve with tens of millions of negative-only steps.
    """
    truth = np.concatenate([h[m] for m, h in zip(masks, maps)])
    if not len(truth):
        raise ValueError("No positive pixels")
    values, counts = np.unique(truth, return_counts=True)
    hist = np.zeros(len(values)+1, dtype=np.int64)
    for heat in maps:
        hist += np.bincount(np.searchsorted(values, heat.ravel(), side="right"), minlength=len(hist))
    tp = counts[::-1].cumsum()
    predicted = hist[:0:-1].cumsum()
    precision = tp / predicted
    recall = tp / len(truth)
    return dict(pixel_ap=float(np.sum(precision * counts[::-1]) / len(truth)),
                pixel_f1=float(np.max(2*precision*recall/(precision+recall+1e-7))))


def evaluate(models, rows, root, evaluator, dark):
    maps = {key: [] for key in models}
    masks = []
    for n, row in enumerate(rows, 1):
        image = load_rgb(root / row["image"])
        shape = image.height, image.width
        size = evaluator.target_size(*shape, 512)
        fields = extract(models, image)
        signal = line_contrast(image, dark_only=True) if dark else None
        for key, model in models.items():
            heat = model.predict_cached(image, fields)
            if dark:
                heat = weight_heat(heat, signal, CERAMIC_SCALE)
            if heat.shape != shape or not np.isfinite(heat).all() or heat.min() < 0 or heat.max() > 1:
                raise ValueError("Invalid heatmap")
            maps[key].append(evaluator._resize_amap(heat, *size) if shape != size else heat.astype(np.float64))
        if row["label"]:
            mask = evaluator.load_gt_mask(str(root / row["mask"]))
            if mask.shape != shape:
                raise ValueError("Misaligned mask")
            mask = evaluator._resize_mask(mask, *size) if shape != size else mask
        else:
            mask = np.zeros(size, dtype=np.uint8)
        masks.append(mask.astype(bool))
        if n % 40 == 0:
            print("development", n, "/", len(rows), flush=True)
    return {key: pixel_pr(masks, arr) for key, arr in maps.items()}


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--categories", nargs="+", default=PILOT)
    p.add_argument("--edges", type=int, nargs="+", default=[256, 336])
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--out", type=Path, default=Path("runs/stage6/dino_layers_v1"))
    p.add_argument("--data-root", type=Path, default=Path("../Omni-AD-30-release"))
    p.add_argument("--split", type=Path, default=Path("../项目记录/第二阶段/验证划分.json"))
    p.add_argument("--weights", type=Path, default=Path("../pretrained/dinov2_vits14_pretrain.pth"))
    p.add_argument("--official-dir", type=Path, default=Path("../赛事资料/官方离线评测脚本"))
    args = p.parse_args()
    sys.path.insert(0, str(args.official_dir.resolve()))
    import eval_offline
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    if digest(args.weights) != DINO_HASH or digest(args.split) != SPLIT_HASH:
        raise ValueError("Wrong weights or split")
    cases = development_cases(read(args.split))
    encoder = PatchEncoder("dinov2_small").eval().requires_grad_(False)
    state = torch.load(args.weights, map_location="cpu", weights_only=True)
    encoder.load_state_dict({k: state[k] for k in encoder.state_dict()})
    del state
    args.out.mkdir(parents=True, exist_ok=True)
    for name in args.categories:
        paths = training_images(args.data_root, name)
        for edge in args.edges:
            start = time.perf_counter()
            file = args.out / f"{name}_{edge}.json"
            config = dict(split=SPLIT_HASH, weights=DINO_HASH, category=name, edge=edge, train=len(paths),
                          development=len(cases[name]), threads=args.threads, script=digest(Path(__file__)))
            if file.exists():
                if read(file)["config"] != config:
                    raise ValueError("Changed run configuration")
                continue
            print(name, edge, len(paths), "train", len(cases[name]), "dev", flush=True)
            encoder.long_edge = edge
            models = {k: LocalModel(encoder, k) for k in LAYERS}
            fit(models, paths)
            banks = {}
            for key, model in models.items():
                path = args.out / f"{name}_{edge}_{key}.pt"
                torch.save(dict(bank=model.bank, scale=model.normal_scale), path)
                banks[key] = digest(path)
            print("banks ready", round(time.perf_counter()-start, 1), flush=True)
            scores = evaluate(models, cases[name], args.data_root, eval_offline, name == "ceramic_wafer")
            write(file, dict(config=config, scores=scores, banks=banks, seconds=time.perf_counter()-start))
            print(name, edge, scores, round(time.perf_counter()-start, 1), flush=True)


if __name__ == "__main__":
    main()
