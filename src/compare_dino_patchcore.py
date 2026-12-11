"""CPU pilot with the team's DINOv2 encoder and the existing category-specific PatchCore bank."""
import argparse
from hashlib import sha256
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import torch

from baseline import line_contrast, weight_heat
from dino_patchcore import DinoPatchCore
from compare_patchcore import read
from dino_patch_encoder import DINO_HASH, PatchEncoder
from evaluate_tiled_full_development import development_cases, pr_metrics, write
from omni_ad import load_rgb, training_images


PILOT = ("spindle_top", "iron_lattice", "infusion_bottle_bottom5", "capacitor1", "ceramic_wafer")
SPLIT_HASH = "fce505814aee304f1b69eb306b9a08019a85cfa151a5ac5d45e772de720f9c54"


def measure(model, rows, root, evaluator, curve, dark_scale=None):
    maps, masks = {"plain": []}, []
    if dark_scale is not None:
        maps["dark"] = []
    for i, row in enumerate(rows, 1):
        image = load_rgb(root / row["image"])
        _, base = model.predict(image)
        raw = image.height, image.width
        shape = evaluator.target_size(*raw, 512)
        if base.shape != raw or not np.isfinite(base).all() or base.min() < 0 or base.max() > 1:
            raise ValueError("Invalid heatmap for " + row["image"])
        maps["plain"].append(evaluator._resize_amap(base, *shape).ravel())
        if dark_scale is not None:
            weighted = weight_heat(base, line_contrast(image, dark_only=True), dark_scale)
            maps["dark"].append(evaluator._resize_amap(weighted, *shape).ravel())
        if row["label"]:
            mask = evaluator.load_gt_mask(str(root / row["mask"]))
            if mask.shape != raw:
                raise ValueError("Mask dimensions do not match")
            mask = evaluator._resize_mask(mask, *shape)
        else:
            mask = np.zeros(shape, dtype=np.uint8)
        masks.append(mask.ravel())
        if i % 25 == 0:
            print("scoring", i, "/", len(rows), flush=True)
    target = np.concatenate(masks)
    result = {}
    for key, arrays in maps.items():
        ap, f1 = pr_metrics(target, np.concatenate(arrays), curve)
        result[key] = dict(pixel_ap=ap, pixel_f1=f1)
    return result


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("../Omni-AD-30-release"))
    parser.add_argument("--weights", type=Path, default=Path("../pretrained/dinov2_vits14_pretrain.pth"))
    parser.add_argument("--split", type=Path, default=Path("../项目记录/第二阶段/验证划分.json"))
    parser.add_argument("--official-dir", type=Path, default=Path("../赛事资料/官方离线评测脚本"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--categories", nargs="+", default=PILOT)
    parser.add_argument("--modes", nargs="+", choices=["tiles", "full"], default=["tiles", "full"])
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--holdout", action="store_true", help="Score saved banks on held-out images only")
    args = parser.parse_args()
    sys.path.insert(0, str(args.official_dir.resolve()))
    import eval_offline
    import metrics

    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    if sha256(args.weights.read_bytes()).hexdigest() != DINO_HASH or sha256(args.split.read_bytes()).hexdigest() != SPLIT_HASH:
        raise ValueError("Unexpected weights or development split")
    state = torch.load(args.weights, map_location="cpu", weights_only=True)
    encoder = PatchEncoder("dinov2_small").eval().requires_grad_(False)
    encoder.load_state_dict({name: state[name] for name in encoder.state_dict()})
    del state
    split = read(args.split)
    cases = development_cases(split)
    args.out.mkdir(exist_ok=True, parents=True)
    stage = "holdout" if args.holdout else "development"
    config = dict(weights=DINO_HASH, split=SPLIT_HASH, torch=str(torch.__version__), threads=args.threads,
                  source={name: sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                          for name in ("baseline.py", "compare_dino_patchcore.py", "dino_patch_encoder.py", "dino_patchcore.py")})
    for category in args.categories:
        paths = training_images(args.data_root, category)
        rows = cases[category] if not args.holdout else [r for r in split["holdout"] if r["category"] == category]
        if not rows:
            raise ValueError("No evaluation rows for " + category)
        for mode in args.modes:
            start = time.perf_counter()
            prefix = args.out / (category + "_" + mode)
            bank_path = prefix.with_suffix(".pt")
            report = prefix.with_suffix("." + stage + ".json")
            if report.exists():
                if read(report)["config"] != config:
                    raise ValueError("Choose a fresh output directory for modified settings")
                continue
            print(category, mode, stage, len(paths), "train", len(rows), "test", flush=True)
            model = DinoPatchCore(encoder, mode == "tiles")
            if args.holdout:
                dev = read(prefix.with_suffix(".development.json"))
                if dev["config"] != config or dev["bank_sha256"] != sha256(bank_path.read_bytes()).hexdigest():
                    raise ValueError("Development bank changed")
                saved = torch.load(bank_path, map_location="cpu", weights_only=True)
                model.bank.copy_(saved["bank"])
                model.normal_scale.copy_(saved["scale"])
            else:
                model.fit(load_rgb(path) for path in paths)
                torch.save(dict(bank=model.bank, scale=model.normal_scale), bank_path)
            before = model.bank.clone(), model.normal_scale.clone()
            print("bank ready", round(time.perf_counter() - start, 1), "s", flush=True)
            # Frozen median of normal ceramic image p99 responses from the earlier study.
            dark_scale = 2.1984477043151855 if category == "ceramic_wafer" else None
            results = measure(model, rows, args.data_root, eval_offline, metrics.precision_recall_curve, dark_scale)
            if not torch.equal(before[0], model.bank) or not torch.equal(before[1], model.normal_scale):
                raise ValueError("Bank changed during prediction")
            write(report, dict(category=category, mode=mode, stage=stage, train=len(paths), images=len(rows),
                               config=config, bank_sha256=sha256(bank_path.read_bytes()).hexdigest(),
                               dark_scale=dark_scale, results=results, seconds=time.perf_counter()-start))
            print(category, mode, results, round(time.perf_counter()-start, 1), "s", flush=True)


if __name__ == "__main__":
    main()
