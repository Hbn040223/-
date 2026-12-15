"""Only the experiment directory is writable. Reuse the archived model and tiled bank."""
from pathlib import Path
import os
import sys
import time


def setup_paths():
    target = Path.cwd()
    root = target.parent
    base = root/"wht_tiles_55_v1"
    surface = root/"wht_surface60_v3"
    folders = [target, surface, root/"wht_focus60_v2", root/"wht_stable60_v1", base]
    sys.path[:0] = [str(p) for p in folders]
    os.chdir(base)
    return target, surface, folders


def main():
    target,surface,folders = setup_paths()
    from tile_bank import setup, digest, read, write
    from tiled_match import TiledMatcher
    from multi10_distance import fit, identities
    import torch
    setup()
    assert digest(surface/"frozen.json") == "754745f064568a6a3e29c854176c0b7b278f397b25bd78a91646927448344a0b"
    for folder in folders[1:]:
        record = read(folder/("trial/selection.json" if folder == folders[-1] else "frozen.json"))
        for name, expected in record["config"]["code"].items():
            assert digest(folder/name)==expected,name
    print("Loading model",flush=True)
    model = TiledMatcher()
    uid = identities(model.detector.matcher.templates)
    assert len(uid)==664 and len(set(uid))==652
    fitfile = target/"fit.json"
    code = digest(target/"multi10_distance.py")
    if not fitfile.exists():
        write(fitfile,dict(fit(model.detector.matcher,uid),code=code))
    config = read(fitfile)
    assert config["code"]==code
    print("Fit",config,flush=True)
    deadline = time.monotonic()+1800
    while not (target/"ready").exists():
        if time.monotonic()>deadline:
            raise TimeoutError("Trial not staged")
        time.sleep(2)
    from multi10_study import run
    with torch.inference_mode():
        run(target,surface,model,uid,config["tau"])


if __name__=="__main__":
    main()
