"""Select tile geometry on development only, then replay the unchanged 448-image split."""
from collections import defaultdict
from functools import partial
from hashlib import sha256
from math import isfinite
from pathlib import Path
from statistics import mean
import sys

import torch

from compare_dino_patchcore import SPLIT_HASH
from compare_patchcore import read
from dino_local_study import LAYERS, PILOT, digest
from dino_patch_encoder import DINO_HASH, PatchEncoder
from evaluate_tiled_full_development import development_cases, write
from run_dino_expansion import options, replay


STUDY = PILOT + ["spindle_top", "iron_lattice", "screw_thread", "resistance13", "solar_panel",
                 "lunch_box_lid", "ice_cream_stick", "silicon_piece1", "wafer2"]
METHODS = ("previous", "256_pair", "256_fusion", "336_pair", "336_fusion")
PIXEL = ("pixel_ap", "pixel_f1")


def choose(scores):
    if any(not isfinite(scores[m][k]) or not 0 <= scores[m][k] <= 1 for m in METHODS for k in PIXEL):
        raise ValueError("Missing or invalid development scores")
    # Pair at 256 is a replication control. It was already considered in the previous study.
    return max(("previous", "256_fusion", "336_pair", "336_fusion"), key=lambda m: scores[m]["pixel_ap"])


def freeze(args):
    cases = development_cases(read(args.split))
    expansion = read(Path("reports/dino-expansion/selection.json"))["categories"]
    original = read(Path("reports/dino-patchcore-pilot/results.json"))["development"]["per_category"]
    rows = {}
    for name in args.categories:
        if name in expansion:
            prior = expansion[name]["scores"]["selected"]
            paired = expansion[name]["scores"]["tiles"]
        else:
            prior = paired = original[name]["dino_tiles_with_ceramic_cue"]
        scores, banks = {"previous": prior}, {}
        for edge in (256, 336):
            data = read(args.banks / f"{name}_{edge}.json")
            cfg = data["config"]
            if (cfg["weights"] != DINO_HASH or cfg["split"] != SPLIT_HASH or cfg["category"] != name
                    or cfg["edge"] != edge or cfg["development"] != len(cases[name])):
                raise ValueError("Wrong trial for " + name)
            for key in LAYERS:
                method = f"{edge}_{key}"
                scores[method] = data["scores"][key]
                banks[method] = data["banks"][key]
                if digest(args.banks / f"{name}_{method}.pt") != banks[method]:
                    raise ValueError("Changed bank for " + name)
        rows[name] = dict(images=len(cases[name]), scores=scores, mode=choose(scores), banks=banks,
                          replication_delta={k: scores["256_pair"][k] - paired[k] for k in PIXEL})
    macro = {m: {k: mean(r["scores"][m if m != "chosen" else r["mode"]][k] for r in rows.values())
                 for k in PIXEL} for m in (*METHODS, "chosen")}
    return dict(split_sha256=SPLIT_HASH, weights=DINO_HASH, categories=rows, macro=macro,
                development_images=sum(r["images"] for r in rows.values()))


def package(source, dest, name, mode, encoder, *, folder, selected):
    prior = torch.load(source, map_location="cpu", weights_only=True)
    if prior["format_version"] != 1 or prior["image_size"] != 256:
        raise ValueError("Unexpected original image scorer")
    if prior.get("feature_mode", "layer2") not in ("layer2", "dinov2_tiles_resnet_image", "dinov2_full_resnet_image"):
        raise ValueError("Expected ResNet statistical image scoring")
    state = {k: v for k, v in prior["state_dict"].items() if not k.startswith("localizer.")}
    edge, key = mode.split("_")
    bank_path = folder / f"{name}_{mode}.pt"
    if digest(bank_path) != selected[name]["banks"][mode]:
        raise ValueError("Bank differs from selection")
    bank = torch.load(bank_path, map_location="cpu", weights_only=True)
    if (bank["bank"].shape != (2048, 384 * len(LAYERS[key])) or not torch.isfinite(bank["bank"]).all()
            or not torch.isfinite(bank["scale"]) or bank["scale"] <= 0):
        raise ValueError("Invalid local descriptors")
    state.update({"localizer.encoder." + k: v for k, v in encoder.items()})
    state.update({"localizer.bank": bank["bank"], "localizer.normal_scale": bank["scale"]})
    torch.save(dict(format_version=1, image_size=256, feature_mode="dinov2_multilayer_tiles_resnet_image",
                    tile_edge=int(edge), layers=LAYERS[key], dark_scale=prior.get("dark_scale"), state_dict=state), dest)


def main():
    p = options()
    p.set_defaults(previous=Path("runs/stage6/unified_dino_expanded_r3"), banks=Path("runs/stage6/dino_layers_v1"),
                   selection=Path("runs/stage6/dino_layers_v1/frozen.json"), out=Path("runs/stage6/unified_layers_v1"))
    p.add_argument("--categories", nargs="+", default=STUDY)
    p.add_argument("--freeze-only", action="store_true")
    args = p.parse_args()
    if digest(args.split) != SPLIT_HASH or digest(args.weights) != DINO_HASH:
        raise ValueError("Inputs differ from prior experiment")
    torch.set_num_threads(2)
    study = freeze(args)
    if not args.selection.exists():
        write(args.selection, study)
    elif read(args.selection) != study:
        raise ValueError("Frozen choices changed")
    print(study["macro"], flush=True)
    print({k: v["mode"] for k, v in study["categories"].items()}, flush=True)
    if args.freeze_only:
        return
    sys.path.insert(0, str(args.official_dir.resolve()))
    import eval_offline
    import metrics

    groups = defaultdict(list)
    for row in read(args.split)["holdout"]:
        groups[row["category"]].append({**row, "id": sha256(row["image"].encode()).hexdigest()[:20]})
    old = read(args.previous / "summary.json")
    if (old != read(Path("reports/dino-expansion/unified.json")) or len(groups) != 29
            or sum(map(len, groups.values())) != 448 or old["categories"].keys() != groups.keys()
            or not set(study["categories"]) <= groups.keys()):
        raise ValueError("Incorrect baseline or holdout split")
    state = torch.load(args.weights, map_location="cpu", weights_only=True)
    encoder = {k: state[k] for k in PatchEncoder("dinov2_small").state_dict()}
    modes = {name: study["categories"].get(name, {}).get("mode", "previous") for name in groups}
    builder = partial(package, folder=args.banks, selected=study["categories"])
    replay(args, digest(args.selection), study, groups, old, modes, encoder, eval_offline, metrics,
           builder=builder, fixed=groups.keys() - set(study["categories"]), target=0.45)


if __name__ == "__main__":
    main()
