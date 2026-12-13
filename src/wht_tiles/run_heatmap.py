"""Load the archived 60.753% pipeline without modifying the old experiments."""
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
    synth=root/"wht_synthetic_v1"
    sys.path[:0]=[str(p) for p in (target,synth,prior,surface,focus,stable,base)]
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
    assert digest(synth/"summary.json")=="0297df36171af183daf861cfc1e4cf23609263c55f0187dc3726dfeaad105ad7"
    cfg=read(synth/"summary.json")["config"]
    assert digest(synth/"synthetic.pt")==cfg["stats"]
    for name,h in cfg["code"].items():
        assert digest(synth/name)==h
    print("Loading frozen detector",flush=True)
    detector=TiledMatcher()
    print("Detector loaded",flush=True)
    start=time.monotonic()
    while not (target/"ready").exists():
        if time.monotonic()-start>3600:
            raise TimeoutError("Heatmap study not staged")
        time.sleep(4)
    from diagnose_heatmaps import run
    run(target,surface,detector)


if __name__=="__main__":
    main()
