"""Paired fixed-method holdout controls. No selection is made on these measurements."""
from collections import defaultdict
from pathlib import Path
from statistics import mean
import sys

import cv2
import torch

from compare_dino_patchcore import SPLIT_HASH
from compare_patchcore import read
from dino_local_study import LAYERS, LocalModel, digest, evaluate
from dino_patch_encoder import DINO_HASH, PatchEncoder
from evaluate_tiled_full_development import write
from run_dino_expansion import options
from run_local_study import METHODS, PIXEL


@torch.inference_mode()
def main():
    p = options()
    p.set_defaults(banks=Path("runs/stage6/dino_layers_v1"), selection=Path("runs/stage6/dino_layers_v1/frozen.json"),
                   out=Path("runs/stage6/dino_layers_controls"))
    args = p.parse_args()
    sys.path.insert(0, str(args.official_dir.resolve()))
    import eval_offline
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    assert digest(args.weights) == DINO_HASH and digest(args.split) == SPLIT_HASH
    selection = read(args.selection)
    frozen_sha = digest(args.selection)
    prior = read(Path("reports/dino-expansion/unified.json"))["categories"]
    groups = defaultdict(list)
    for row in read(args.split)["holdout"]:
        groups[row["category"]].append(row)
    state = torch.load(args.weights, map_location="cpu", weights_only=True)
    encoder = PatchEncoder("dinov2_small").eval().requires_grad_(False)
    encoder.load_state_dict({k: state[k] for k in encoder.state_dict()})
    del state
    args.out.mkdir(exist_ok=True, parents=True)
    controls = {}
    for name, choice in selection["categories"].items():
        row = {"previous": {k: prior[name]["metrics"][k] for k in PIXEL}}
        for edge in (256, 336):
            path = args.out / f"{name}_{edge}.json"
            if not path.exists():
                encoder.long_edge = edge
                models = {key: LocalModel(encoder, key) for key in LAYERS}
                for key, model in models.items():
                    bank_file = args.banks / f"{name}_{edge}_{key}.pt"
                    if digest(bank_file) != choice["banks"][f"{edge}_{key}"]:
                        raise ValueError("Wrong frozen bank")
                    bank = torch.load(bank_file, map_location="cpu", weights_only=True)
                    model.bank.copy_(bank["bank"])
                    model.normal_scale.copy_(bank["scale"])
                scores = evaluate(models, groups[name], args.data_root, eval_offline, name == "ceramic_wafer")
                write(path, dict(scores=scores, selection_sha256=frozen_sha))
            cached = read(path)
            if cached["selection_sha256"] != frozen_sha:
                raise ValueError("Mismatched controls")
            for key, score in cached["scores"].items():
                row[f"{edge}_{key}"] = score
        controls[name] = row
        print(name, [round(row[m]["pixel_ap"]*100, 2) for m in METHODS], flush=True)
    macro = {m: {k: mean(row[m][k] for row in controls.values()) for k in PIXEL} for m in METHODS}
    projected = {m: {k: mean(controls[n][m][k] if n in controls else r["metrics"][k]
                              for n, r in prior.items()) for k in PIXEL} for m in METHODS}
    write(args.out / "summary.json", dict(selection_sha256=frozen_sha, categories=controls,
                                        macro=macro, recomposed_29=projected))
    print(macro, projected, flush=True)


if __name__ == "__main__":
    main()
