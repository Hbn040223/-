"""Replay 29 categories from a frozen development decision, retaining the five prior models."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
from pathlib import Path
from statistics import mean
import sys

import numpy as np
import torch

from compare_dino_patchcore import PILOT, SPLIT_HASH
from compare_patchcore import read
from dino_patch_encoder import DINO_HASH, PatchEncoder
from evaluate_tiled_full_development import METRICS, write
from run_dark_contrast_holdout import digest, score_predictions
from run_dino_holdout import predict
from select_dino_modes import select_mode


def frozen_modes(selection, groups):
    choices = selection["categories"]
    if (selection["config"]["weights"] != DINO_HASH or selection["config"]["split"] != SPLIT_HASH
            or set(selection["fixed_pilot"]) != set(PILOT)
            or choices.keys() != (groups.keys() - set(PILOT)) | {"webbing"}):
        raise ValueError("Wrong model, development split or categories")
    for name, row in choices.items():
        if row["mode"] != select_mode(row["scores"]):
            raise ValueError("Selection changed for " + name)
    return {name: "previous" if name in PILOT else choices[name]["mode"] for name in groups}


def load_inputs(args):
    if digest(args.split) != SPLIT_HASH or digest(args.weights) != DINO_HASH:
        raise ValueError("Wrong split or weights")
    selection = read(args.selection)
    groups = defaultdict(list)
    for row in read(args.split)["holdout"]:
        groups[row["category"]].append({**row, "id": sha256(row["image"].encode()).hexdigest()[:20]})
    old = read(args.previous / "summary.json")
    if (old["split_sha256"] != SPLIT_HASH or old["categories"].keys() != groups.keys()
            or len(groups) != 29 or sum(map(len, groups.values())) != 448
            or {n for n, r in old["categories"].items() if r["dino_tiles"]} != set(PILOT)):
        raise ValueError("Expected the original five-class DINO integration")
    modes = frozen_modes(selection, groups)
    state = torch.load(args.weights, map_location="cpu", weights_only=True)
    encoder = {k: state[k] for k in PatchEncoder("dinov2_small").state_dict()}
    return selection, groups, old, modes, encoder


def options():
    p = argparse.ArgumentParser(description=__doc__)
    for key, default in {
        "data-root": "../Omni-AD-30-release", "split": "../项目记录/第二阶段/验证划分.json",
        "official-dir": "../赛事资料/官方离线评测脚本", "weights": "../pretrained/dinov2_vits14_pretrain.pth",
        "banks": "runs/stage6/dino_expand_v1", "previous": "runs/stage6/unified_dino_holdout",
        "selection": "runs/stage6/dino_expand_v1/selection.json", "out": "runs/stage6/unified_dino_expanded",
    }.items():
        p.add_argument("--" + key, type=Path, default=Path(default))
    return p


def main():
    args = options().parse_args()
    sys.path.insert(0, str(args.official_dir.resolve()))
    import eval_offline
    import metrics

    torch.set_num_threads(2)
    frozen_sha = digest(args.selection)
    selection, groups, old, modes, encoder = load_inputs(args)
    replay(args, frozen_sha, selection, groups, old, modes, encoder, eval_offline, metrics)


def replay(args, frozen_sha, selection, groups, old, modes, encoder, eval_offline, metrics,
           builder=None, fixed=PILOT, target=0.25):
    args.out.mkdir(parents=True, exist_ok=False)
    write(args.out / "frozen.json", dict(selection_sha256=frozen_sha, modes=modes))
    order = sorted(groups, key=lambda n: (modes[n] == "previous", -len(groups[n]), n))
    results = {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = {pool.submit(predict, args, name, groups[name], old["categories"][name],
                            selection, encoder, modes[name], builder): name for name in order}
        for i, job in enumerate(as_completed(jobs), 1):
            name = jobs[job]
            checkpoint = job.result()
            folder = args.out / name
            actual = score_predictions(groups[name], folder / "input/pred", args.data_root, eval_offline, metrics)
            prior = old["categories"][name]["metrics"]
            if not all(np.isfinite(list(actual.values()))) or any(
                    actual[k] != prior[k] for k in METRICS if k.startswith("image_") or modes[name] == "previous"):
                raise ValueError("Invalid result or changed control for " + name)
            delta = {k: actual[k] - prior[k] for k in METRICS}
            results[name] = dict(images=len(groups[name]), checkpoint_sha256=checkpoint, metrics=actual,
                                 mode=modes[name], previous=prior, difference=delta)
            write(folder / "metrics.json", results[name])
            print(f"[{i}/29] {name} {modes[name]} n={len(groups[name])} "
                  f"AP={actual['pixel_ap']:.4%} change={delta['pixel_ap']:+.4%}", flush=True)
    if digest(args.selection) != frozen_sha:
        raise ValueError("Selection was modified during the run")
    macro = {k: mean(r["metrics"][k] for r in results.values()) for k in METRICS}
    report = dict(images=sum(r["images"] for r in results.values()), device="cpu", split_sha256=SPLIT_HASH,
                  selection_sha256=frozen_sha, dino_weights_sha256=DINO_HASH, macro=macro,
                  previous_macro=old["macro"], categories=dict(sorted(results.items())),
                  exact_image_scores=sum(map(len, groups.values())),
                  exact_unchanged_maps=sum(len(groups[n]) for n in groups if modes[n] == "previous"),
                  new_categories=dict(Counter(m for n, m in modes.items() if n not in fixed)))
    write(args.out / "summary.json", report)
    print(macro, "target reached", macro["pixel_ap"] >= target, flush=True)


if __name__ == "__main__":
    main()
