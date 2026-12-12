"""Supplementary run for two global-only branches, using the unchanged global detector."""
from pathlib import Path
from types import SimpleNamespace
import os
import sys
import time


def main():
    target=Path.cwd()
    focus=target.parent/"wht_focus60_v2"
    prev=target.parent/"wht_stable60_v1"
    orig=target.parent/"wht_tiles_55_v1"
    sys.path[:0]=[str(target),str(focus),str(prev),str(orig)]
    os.chdir(orig)
    print("Checking baseline",flush=True)
    from tile_bank import setup,digest,read,BASE
    import stability_study
    from vit_ad import Detector
    assert digest(focus/"frozen.json")=="dd3d97e4e405b2d89ef3ad46426dd411549dad995fb681576c8c9fcd0cb93767"
    for root,conf in [(orig,"trial/selection.json"),(prev,"frozen.json"),(focus,"frozen.json")]:
        for name,sha in read(root/conf)["config"]["code"].items():
            assert digest(root/name)==sha
    start=time.monotonic()
    while not (focus/"summary.json").exists():
        if time.monotonic()-start>2400:
            raise TimeoutError("Global replay pending")
        time.sleep(8)
    setup()
    print("Loading global model",flush=True)
    model=SimpleNamespace(detector=Detector(BASE/"model.pt","cuda"),
                          groups=[Path(p).parts[0] for p in read(Path("references.json"))])
    print("Ready",flush=True)
    while not (target/"ready").exists():
        if time.monotonic()-start>3600:
            raise TimeoutError("Code pending")
        time.sleep(4)
    from surface_study import run
    run(target,focus,model)


if __name__=="__main__":
    main()
