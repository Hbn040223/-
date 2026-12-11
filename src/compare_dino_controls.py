"""Score the two fixed alternatives after freezing the mixed policy. Never revise the selection."""
from pathlib import Path
from statistics import mean
import sys

import cv2
import torch

from compare_dino_patchcore import PILOT, measure
from compare_patchcore import read
from dino_patch_encoder import PatchEncoder
from dino_patchcore import DinoPatchCore
from evaluate_tiled_full_development import write
from run_dark_contrast_holdout import digest
from run_dino_expansion import load_inputs, options
from select_dino_modes import PIXEL


def main():
    p = options()
    p.add_argument("--controls", type=Path, default=Path("runs/stage6/dino_expanded_controls"))
    args = p.parse_args()
    sys.path.insert(0, str(args.official_dir.resolve()))
    import eval_offline
    import metrics

    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    selection_sha = digest(args.selection)
    selection, groups, old, modes, state = load_inputs(args)
    if read(args.out / "frozen.json") != dict(selection_sha256=selection_sha, modes=modes):
        raise ValueError("Missing or inconsistent frozen policy")
    args.controls.mkdir(exist_ok=True, parents=True)
    encoder = PatchEncoder("dinov2_small").eval().requires_grad_(False)
    encoder.load_state_dict(state)
    alternate = {}
    for name in sorted(groups.keys() - set(PILOT), key=lambda n: (len(groups[n]), n)):
        for mode in ("full", "tiles"):
            if mode == modes[name]:
                continue  # use the measured unified prediction for that combination
            key = name + "_" + mode
            path = args.banks / (key + ".pt")
            out = args.controls / (key + ".json")
            if digest(path) != selection["banks"][key]:
                raise ValueError("Feature bank differs for " + key)
            if not out.exists():
                model = DinoPatchCore(encoder, mode == "tiles")
                saved = torch.load(path, map_location="cpu", weights_only=True)
                model.bank.copy_(saved["bank"])
                model.normal_scale.copy_(saved["scale"])
                scores = measure(model, groups[name], args.data_root, eval_offline, metrics.precision_recall_curve)["plain"]
                write(out, dict(key=key, selection_sha256=selection_sha, images=len(groups[name]), metrics=scores))
            record = read(out)
            if (record["key"] != key or record["selection_sha256"] != selection_sha
                    or record["images"] != len(groups[name])):
                raise ValueError("Wrong control file " + key)
            alternate[key] = record["metrics"]
            print(key, alternate[key], flush=True)
    summary_path = args.out / "summary.json"
    if not summary_path.exists():
        print("Controls complete. Re-run once the unified summary is ready to combine results.")
        return
    unified = read(summary_path)
    if unified["selection_sha256"] != selection_sha or digest(args.selection) != selection_sha:
        raise ValueError("Frozen policy changed")
    paired = {}
    for name in sorted(groups):
        record = unified["categories"][name]
        if record["mode"] != modes[name] or record["images"] != len(groups[name]):
            raise ValueError("Mismatched measured results")
        row = {"previous": {k: old["categories"][name]["metrics"][k] for k in PIXEL},
               "selected": {k: record["metrics"][k] for k in PIXEL}}
        for mode in ("full", "tiles"):
            row[mode] = row["selected"] if name in PILOT or mode == modes[name] else alternate[name + "_" + mode]
        paired[name] = row
    def macro(names):
        return {m: {k: mean(paired[n][m][k] for n in names) for k in PIXEL}
                for m in ("previous", "full", "tiles", "selected")}
    data = dict(selection_sha256=selection_sha, fixed_pilot=list(PILOT), categories=paired,
                macro_24=macro(groups.keys() - set(PILOT)), macro_29=macro(groups.keys()))
    write(args.controls / "summary.json", data)
    print(data["macro_29"], flush=True)


if __name__ == "__main__":
    main()
