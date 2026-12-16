"""Verify the frozen pipeline before loading the single-image detector."""
from pathlib import Path
import time
from run_multi10 import setup_paths


def main():
    target,surface,folders = setup_paths()
    from tile_bank import setup,read,digest
    from tiled_match import TiledMatcher
    import torch
    setup()
    torch.cuda.set_per_process_memory_fraction(.15,0)
    assert digest(surface/"frozen.json")=="754745f064568a6a3e29c854176c0b7b278f397b25bd78a91646927448344a0b"
    for folder in folders[1:]:
        record = read(folder/("trial/selection.json" if folder==folders[-1] else "frozen.json"))
        for name,h in record["config"]["code"].items():
            assert digest(folder/name)==h,name
    root = target.parent
    for directory,name in (("wht_structure_v1","structure_refine.py"),
                           ("wht_shortcrack_v1","shortcrack.py"),("wht_match8_v1","match8_local.py"),
                           ("wht_multi10_v1","multi10_score.py"),("wht_multi10_v1","run_multi10.py")):
        assert digest(root/directory/name)==digest(target/name),name
    print("Loading frozen model",flush=True)
    model = TiledMatcher()
    print("Model ready",flush=True)
    deadline = time.monotonic()+1200
    while not (target/"ready").exists():
        if time.monotonic()>deadline:
            raise TimeoutError("Missing study files")
        time.sleep(2)
    from integrated12_study import run
    with torch.inference_mode():
        run(target,surface,model)


if __name__=="__main__":
    main()
