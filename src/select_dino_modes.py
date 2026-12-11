"""Freeze new-category localization using only the fixed development scores."""
import argparse
from collections import Counter
from hashlib import sha256
from math import isfinite
from pathlib import Path
from statistics import mean

from compare_dino_patchcore import PILOT, SPLIT_HASH
from compare_patchcore import read
from dino_patch_encoder import DINO_HASH
from evaluate_tiled_full_development import development_cases, write
from omni_ad import training_images


PIXEL = ("pixel_ap", "pixel_f1")
MODES = ("previous", "full", "tiles")


def select_mode(scores):
    """Prefer the existing model, then full image, on exact AP ties."""
    if not all(isfinite(scores[m][k]) and 0 <= scores[m][k] <= 1 for m in MODES for k in PIXEL):
        raise ValueError("Invalid development metrics")
    return max(MODES, key=lambda m: scores[m]["pixel_ap"])


def macro(rows):
    return {mode: {k: mean(row["scores"][mode][k] for row in rows) for k in PIXEL}
            for mode in (*MODES, "selected")}


def freeze(args):
    if sha256(args.split.read_bytes()).hexdigest() != SPLIT_HASH:
        raise ValueError("Unexpected split")
    cases = development_cases(read(args.split))
    base = read(args.baseline)
    if SPLIT_HASH not in base["config"]["source_sha256"].values() or base["config"]["resize_long_edge"] != 512:
        raise ValueError("Unpaired baseline")
    config, results, banks = None, {}, {}
    for name, rows in cases.items():
        if name in PILOT:
            continue
        prior = base["categories"][name]
        n = len(training_images(args.data_root, name))
        if prior["development_images"] != len(rows) or prior["train_images"] != n:
            raise ValueError("Different sample counts for " + name)
        scores = {"previous": {k: prior["baseline"][k] for k in PIXEL}}
        for mode in ("full", "tiles"):
            key = name + "_" + mode
            dev = read(args.banks / (key + ".development.json"))
            sha = sha256((args.banks / (key + ".pt")).read_bytes()).hexdigest()
            if config is None:
                config = dev["config"]
            if (dev["config"] != config or config["split"] != SPLIT_HASH or config["weights"] != DINO_HASH
                    or dev["category"] != name or dev["stage"] != "development" or dev["mode"] != mode
                    or dev["images"] != len(rows) or dev["train"] != n or dev["bank_sha256"] != sha
                    or dev["dark_scale"] is not None):
                raise ValueError("Unpaired model or development rows for " + key)
            banks[key] = sha
            scores[mode] = dev["results"]["plain"]
        chosen = select_mode(scores)
        scores["selected"] = scores[chosen]
        results[name] = dict(mode=chosen, images=len(rows), normal_train=n, scores=scores)
    if len(results) != 25 or sum(x["images"] for x in results.values()) != 1480:
        raise ValueError("Incomplete expansion")
    return dict(rule="max development pixel AP, tie order: previous, full, tiles",
                fixed_pilot=list(PILOT), config=config, banks=banks, categories=results,
                counts=dict(Counter(x["mode"] for x in results.values())), macro=macro(results.values()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", type=Path, default=Path("../项目记录/第二阶段/验证划分.json"))
    p.add_argument("--data-root", type=Path, default=Path("../Omni-AD-30-release"))
    p.add_argument("--baseline", type=Path, default=Path("../项目记录/第五阶段/30类裁图定位对照.json"))
    p.add_argument("--banks", type=Path, default=Path("runs/stage6/dino_expand_v1"))
    p.add_argument("--out", type=Path, default=Path("runs/stage6/dino_expand_v1/selection.json"))
    args = p.parse_args()
    result = freeze(args)
    if args.out.exists() and read(args.out) != result:
        raise ValueError("Selection differs from the frozen file. Use a new output path.")
    if not args.out.exists():
        write(args.out, result)
    print(result["counts"], result["macro"])
    print("selection_sha256", sha256(args.out.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
