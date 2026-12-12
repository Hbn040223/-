"""Run from the focus study directory on the same data and weights as stable60_v1."""
from pathlib import Path
import os
import sys
import time


def main():
    target=Path.cwd()
    prev=target.parent/"wht_stable60_v1"
    orig=target.parent/"wht_tiles_55_v1"
    sys.path[:0]=[str(target),str(prev),str(orig)]
    os.chdir(orig)
    from tile_bank import setup,digest,read
    from tiled_match import TiledMatcher
    setup()
    print("Checking 57.106% baseline",flush=True)
    assert digest(prev/"recipe.json")=="90326e13d275606bd49ea8ca7902eeed424127e427862a29a9e7f256d2405822"
    assert digest(prev/"frozen.json")=="fa71960703bb018f7043fcacba7956b68a3718cb655717cbb9f44b06c2c908e9"
    for root,conf in [(orig,"trial/selection.json"),(prev,"frozen.json")]:
        for name,sha in read(root/conf)["config"]["code"].items():
            assert digest(root/name)==sha
    print("Loading detector",flush=True)
    detector=TiledMatcher()
    print("Detector ready",flush=True)
    start=time.monotonic()
    while not (target/"ready").exists():
        if time.monotonic()-start>1800:
            raise TimeoutError("Evaluation not yet staged")
        time.sleep(3)
    from focus_study import run
    run(target,prev,detector)


if __name__=="__main__":
    main()
