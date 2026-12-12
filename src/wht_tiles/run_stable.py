"""Load the archived 55.28% detector once in a sibling run folder."""
import argparse
import os
from pathlib import Path
import sys
import time

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--wait", action="store_true", help="Wait for the evaluation module while warming the frozen checkpoint")
    args=p.parse_args()
    target=Path.cwd()
    original=target.parent/"wht_tiles_55_v1"
    sys.path.insert(1,str(original))
    os.chdir(original)
    print("Loading original checkpoint",flush=True)
    from tile_bank import setup,digest,read
    from tiled_match import TiledMatcher
    setup()
    assert digest(Path("trial/selection.json"))=="48ae61943f51e1c49f00496590e2aeb61a60a83fcd1f45bf785bc85f005f8070"
    assert digest(Path("trial/summary.json"))=="451d114389c5a8da016e18e7bd4dd691926eb4bbd119a23a56e335011507797a"
    for name,sha in read(Path("trial/selection.json"))["config"]["code"].items():
        assert digest(Path(name))==sha
    import evaluate_full,eval_offline
    model=TiledMatcher()
    print("Normal banks loaded",flush=True)
    if args.wait:
        start=time.monotonic()
        while not (target/"ready").is_file():
            if time.monotonic()-start>1800:
                raise TimeoutError("No experiment staged")
            time.sleep(5)
    from stability_study import run
    run(target,model)

if __name__=="__main__":
    main()
