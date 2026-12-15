"""Layer separation experiment on the archived full development split."""
from pathlib import Path
import time
import torch
from run_multi10 import setup_paths


@torch.inference_mode()
def main():
    target,surface,folders = setup_paths()
    from tile_bank import setup,read,digest
    from tiled_match import TiledMatcher
    from multi10_distance import identities
    from layers11_bank import fit
    setup()
    assert digest(surface/"frozen.json")=="754745f064568a6a3e29c854176c0b7b278f397b25bd78a91646927448344a0b"
    for folder in folders[1:]:
        record = read(folder/("trial/selection.json" if folder==folders[-1] else "frozen.json"))
        for name,h in record["config"]["code"].items():
            assert digest(folder/name)==h,name
    prev = target.parent/"wht_multi10_v1"
    assert digest(prev/"summary.json")=="3a9eb38b5ea4cd5df02d1e3e212de03aaf6c6a97ec7747a3239b7a005688e0fb"
    for k,h in read(prev/"manifest.json")["code"].items():
        assert digest(target/k)==h,k
    print("Loading model",flush=True)
    model = TiledMatcher()
    banks,meta = fit(model,identities(model.detector.matcher.templates),target)
    print("Bank ready",meta,flush=True)
    deadline = time.monotonic()+1800
    while not (target/"ready").exists():
        if time.monotonic()>deadline:
            raise TimeoutError("Trial not staged")
        time.sleep(2)
    from layers11_study import run
    run(target,surface,model,banks,meta)


if __name__=="__main__":
    main()
