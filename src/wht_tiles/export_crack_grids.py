"""Archive the exact input to the ceramic postprocessor for paired CPU replays."""
from pathlib import Path
import os
import sys
import numpy as np
import torch


@torch.inference_mode()
def main():
    target = Path.cwd()
    root = target.parent
    base = root / "wht_tiles_55_v1"
    surface = root / "wht_surface60_v3"
    prior = root / "wht_shortcrack_v1"
    folders = [prior, root/"wht_structure_v1", root/"wht_calibration_v1", surface,
               root/"wht_focus60_v2", root/"wht_stable60_v1", base]
    sys.path[:0] = [str(folder) for folder in folders]
    os.chdir(base)
    from tile_bank import setup, read, digest, write, PROJECT, DATA, SPLIT_HASH
    from tiled_match import TiledMatcher
    from stability_study import fetch
    from focus_maps import normal_prints
    from structure_refine import CERAMIC, grid, restore
    from shortcrack import predict

    setup()
    split = PROJECT / "项目记录/第二阶段/验证划分.json"
    assert digest(split) == SPLIT_HASH
    assert digest(prior/"summary.json") == "00501c4a5edfd66f65e2532f0d09666910156ce33214964cac20afe2c9c8a595"
    config = read(prior/"summary.json")["config"]
    assert digest(surface/"frozen.json") == config["recipe"]
    for name,expected in config["code"].items():
        assert digest(prior/name) == expected
    recipe = read(surface/"frozen.json")["recipe"]
    rows = [row for row in read(split)["holdout"] if row["category"] == CERAMIC]
    old = read(root/"wht_global30_v4/holdout/ceramic_wafer.json")
    assert len(rows) == 29 and [r["image"] for r in rows] == old["paths"]
    print("Loading detector",flush=True)
    detector = TiledMatcher()
    templates = normal_prints(DATA)
    grids = []
    for index, (row, image) in enumerate(zip(rows,fetch(rows),strict=True)):
        score,route,fields = predict(detector,image,recipe,templates,compare=True)
        assert route == CERAMIC and abs(score-old["scores"][index]) < 1e-6
        grids.append(restore(fields["raw"].astype("f",copy=False),grid(image.size)))
        del fields
        print("grid",index+1,flush=True)
    archive = target/"grids.npy"
    np.save(archive,np.stack(grids),allow_pickle=False)
    write(target/"grids.json",dict(sha=digest(archive),code=digest(Path(__file__)),
                                   paths=old["paths"],recipe=config["recipe"],split=SPLIT_HASH))
    print("COMPLETE", digest(archive),flush=True)


if __name__ == "__main__":
    main()
