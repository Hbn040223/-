"""Package five frozen DINO tile banks and replay the entire holdout through platform_entry."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import shutil
from statistics import mean
import sys

import numpy as np
import torch

from baseline import NormalFeatureModel, TiledPatchCoreWithStatisticalImageScore
from compare_dino_patchcore import PILOT, SPLIT_HASH
from compare_patchcore import read
from dino_patch_encoder import DINO_HASH, PatchEncoder
from dino_patchcore import DinoTilesWithResNetScore
from evaluate_tiled_full_development import METRICS, write
from platform_entry import run as platform_run
from run_dark_contrast_holdout import digest, score_predictions


def package(source, destination, encoder, bank_path, dark_scale, mode="tiles"):
    if mode not in ("full", "tiles"):
        raise ValueError("Unknown DINO geometry")
    feature_mode = DinoTilesWithResNetScore.feature_mode if mode == "tiles" else "dinov2_full_resnet_image"
    old = torch.load(source, map_location="cpu", weights_only=True)
    if old["format_version"] != 1 or old["image_size"] != 256:
        raise ValueError("Unexpected image scoring model")
    # Early checkpoints omit feature_mode; load_model treats them as the layer2 baseline.
    old_mode = old.get("feature_mode", NormalFeatureModel.feature_mode)
    state = dict(old["state_dict"])
    if old_mode == TiledPatchCoreWithStatisticalImageScore.feature_mode:
        state["normal_scale"] = state.pop("statistical_scale")
        del state["bank"]
    elif old_mode != NormalFeatureModel.feature_mode:
        raise ValueError("Unsupported image scoring mode")
    bank = torch.load(bank_path, map_location="cpu", weights_only=True)
    if (bank["bank"].shape != (2048, 768) or not torch.isfinite(bank["bank"]).all()
            or not torch.isfinite(bank["scale"]) or bank["scale"] <= 0):
        raise ValueError("Invalid DINO bank")
    state["localizer.bank"] = bank["bank"]
    state["localizer.normal_scale"] = bank["scale"]
    state.update({"localizer.encoder." + key: value for key, value in encoder.items()})
    torch.save(dict(format_version=1, image_size=256, feature_mode=feature_mode,
                    state_dict=state, dark_scale=dark_scale), destination)


def predict(args, name, rows, prior, pilot, encoder, mode, builder=None):
    source = args.previous / name
    if (read(source / "selection.json") != rows or prior["images"] != len(rows)
            or digest(source / "input/model/output.bin") != prior["checkpoint_sha256"]):
        raise ValueError("Unpaired old checkpoint or images for " + name)
    folder = args.out / name
    mount = folder / "input"
    imgs = mount / "imgs"
    imgs.mkdir(parents=True)
    for row in rows:
        shutil.copyfile(args.data_root / row["image"], imgs / (row["id"] + ".png"))
    write(folder / "selection.json", rows)
    dest = mount / "model/output.bin"
    dest.parent.mkdir()
    if mode != "previous" and builder is not None:
        builder(source / "input/model/output.bin", dest, name, mode, encoder)
    elif mode != "previous":
        key = name + "_" + mode
        bank = args.banks / (key + ".pt")
        trial = read(args.banks / (key + ".development.json"))
        if (digest(bank) != pilot["banks"][key] or trial["bank_sha256"] != pilot["banks"][key]
                or trial["config"] != pilot["config"] or trial["category"] != name or trial["mode"] != mode
                or (trial["dark_scale"] is not None) != (name == "ceramic_wafer")):
            raise ValueError("Wrong frozen DINO inputs for " + name)
        package(source / "input/model/output.bin", dest, encoder, bank, trial["dark_scale"], mode)
    else:
        shutil.copyfile(source / "input/model/output.bin", dest)
    write(mount / "param.json", dict(algorithmType=103, platType=1, modelPath="/model/output.bin", imagePath="/imgs"))
    platform_run(argparse.Namespace(mode="predict", device="cpu", input=mount, output=folder / "display"))
    pred = mount / "pred"
    meta = read(pred / "inference.json")
    current, previous = read(pred / "pred.json"), read(source / "input/pred/pred.json")
    if (meta["device"] != "cpu" or not meta["state_unchanged"] or len(meta["images"]) != len(rows)
            or current.keys() != previous.keys() or len(current) != len(rows)):
        raise ValueError("Incomplete or unfrozen predictions for " + name)
    for key, item in current.items():
        if item["anomaly_score"] != previous[key]["anomaly_score"]:
            raise ValueError("Image score changed for " + key)
        if mode == "previous" and not np.array_equal(
                np.load(pred / item["anomaly_map"], mmap_mode="r"),
                np.load(source / "input/pred" / previous[key]["anomaly_map"], mmap_mode="r")):
            raise ValueError("Unexpected change to heatmap for " + key)
    return digest(dest)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key, default in {
        "data-root": "../Omni-AD-30-release", "split": "../项目记录/第二阶段/验证划分.json",
        "official-dir": "../赛事资料/官方离线评测脚本", "weights": "../pretrained/dinov2_vits14_pretrain.pth",
        "banks": "runs/stage6/dino_pilot_v1", "previous": "runs/stage6/unified_dark_holdout",
        "pilot": "reports/dino-patchcore-pilot/results.json", "out": "runs/stage6/unified_dino_holdout",
    }.items():
        p.add_argument("--" + key, type=Path, default=Path(default))
    args = p.parse_args()
    sys.path.insert(0, str(args.official_dir.resolve()))
    import eval_offline
    import metrics

    torch.set_num_threads(2)
    old = read(args.previous / "summary.json")
    pilot = read(args.pilot)
    if (digest(args.split) != SPLIT_HASH or old["split_sha256"] != SPLIT_HASH
            or pilot["config"]["split"] != SPLIT_HASH or digest(args.weights) != DINO_HASH
            or pilot["config"]["weights"] != DINO_HASH or set(PILOT) != set(pilot["holdout"]["per_category"])):
        raise ValueError("Unexpected split, encoder or pilot")
    groups = defaultdict(list)
    for row in read(args.split)["holdout"]:
        groups[row["category"]].append({**row, "id": sha256(row["image"].encode()).hexdigest()[:20]})
    if groups.keys() != old["categories"].keys() or len(groups) != 29 or sum(map(len, groups.values())) != 448:
        raise ValueError("Incomplete 29-category split")
    state = torch.load(args.weights, map_location="cpu", weights_only=True)
    encoder = {k: state[k] for k in PatchEncoder("dinov2_small").state_dict()}
    args.out.mkdir(parents=True, exist_ok=False)
    order = [*PILOT, *sorted(groups.keys() - set(PILOT))]
    results = {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = {name: pool.submit(predict, args, name, groups[name], old["categories"][name], pilot, encoder,
                                  "tiles" if name in PILOT else "previous")
                for name in order}
        for i, name in enumerate(order, 1):
            digest_model = jobs[name].result()
            folder = args.out / name
            actual = score_predictions(groups[name], folder / "input/pred", args.data_root, eval_offline, metrics)
            if not all(np.isfinite(list(actual.values()))):
                raise ValueError("Invalid metrics for " + name)
            expected = dict(old["categories"][name]["metrics"])
            if name in PILOT:
                expected.update(pilot["holdout"]["per_category"][name]["dino_tiles_with_ceramic_cue"])
            delta = {k: actual[k] - expected[k] for k in METRICS}
            results[name] = dict(images=len(groups[name]), checkpoint_sha256=digest_model, metrics=actual,
                                 dino_tiles=name in PILOT, difference_from_expected=delta)
            write(folder / "metrics.json", results[name])
            print(f"[{i}/29] {name} n={len(groups[name])} AP={actual['pixel_ap']:.6%} "
                  f"delta={delta['pixel_ap']:+.3g}", flush=True)
    macro = {k: mean(r["metrics"][k] for r in results.values()) for k in METRICS}
    report = dict(images=sum(len(g) for g in groups.values()), categories=results, device="cpu",
                  split_sha256=SPLIT_HASH, dino_weights_sha256=DINO_HASH, macro=macro, previous_macro=old["macro"],
                  expected_pixel=pilot["recomposed_29_holdout"], exact_image_scores=448,
                  exact_unchanged_maps=sum(len(groups[k]) for k in groups if k not in PILOT),
                  max_metric_difference=max(abs(x) for r in results.values() for x in r["difference_from_expected"].values()))
    write(args.out / "summary.json", report)
    print(macro, "max absolute difference", report["max_metric_difference"], flush=True)


if __name__ == "__main__":
    main()
