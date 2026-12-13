"""Re-evaluate short-crack protection on development images only."""
from pathlib import Path
import os
import sys
import time


def main():
    target=Path.cwd()
    root=target.parent
    base=root/"wht_tiles_55_v1"
    stable=root/"wht_stable60_v1"
    focus=root/"wht_focus60_v2"
    surface=root/"wht_surface60_v3"
    prior=root/"wht_calibration_v1"
    sys.path[:0]=[str(p) for p in (target,root/"wht_structure_v1",prior,surface,focus,stable,base)]
    os.chdir(base)
    print("Checking archived pipeline",flush=True)
    from tile_bank import setup,digest,read
    from tiled_match import TiledMatcher
    from stability_study import ev
    setup()
    assert digest(surface/"frozen.json")=="754745f064568a6a3e29c854176c0b7b278f397b25bd78a91646927448344a0b"
    assert digest(prior/"summary.json")=="bfa67812770f30c5300d19463e5074e3c1f8b617c91aed3a6faa48b5f3e7a6be"
    for name,h in read(prior/"summary.json")["config"]["code"].items():
        assert digest(prior/name)==h
    for folder in (base,stable,focus,surface):
        config=read(folder/("trial/selection.json" if folder==base else "frozen.json"))["config"]
        for file,h in config["code"].items():
            assert digest(folder/file)==h
    assert digest(root/"wht_structure_v1"/"structure_refine.py")=="80fca10de21998c393d16ee210d34bd848ca376fb27d734665b695318a7f8d12"
    print("Loading frozen detector",flush=True)
    detector=TiledMatcher()
    print("Detector loaded",flush=True)
    start=time.monotonic()
    while not (target/"ready").exists():
        if time.monotonic()-start>3600:
            raise TimeoutError("Short-crack study not staged")
        time.sleep(4)
    from shortcrack_study import run
    run(target,surface,detector)


if __name__=="__main__":
    main()
