"""Stage the archived model for the three-product development-only comparison."""
from pathlib import Path
import os
import sys
import time


def main():
    target = Path.cwd()
    root = target.parent
    base = root/"wht_tiles_55_v1"
    surface = root/"wht_surface60_v3"
    folders = [target, surface, root/"wht_focus60_v2", root/"wht_stable60_v1", base]
    sys.path[:0] = [str(p) for p in folders]
    os.chdir(base)
    from tile_bank import setup, digest, read
    from tiled_match import TiledMatcher

    setup()
    assert digest(surface/"frozen.json") == "754745f064568a6a3e29c854176c0b7b278f397b25bd78a91646927448344a0b"
    for folder in folders[1:]:
        record = read(folder/("trial/selection.json" if folder == base else "frozen.json"))
        for name, expected in record["config"]["code"].items():
            assert digest(folder/name) == expected, name
    print("Loading model",flush=True)
    model = TiledMatcher()
    print("Detector loaded",flush=True)
    deadline = time.monotonic()+3600
    while not (target/"ready").exists():
        if time.monotonic() > deadline:
            raise TimeoutError("Experiment not staged")
        time.sleep(4)
    from match8_study import run
    run(target, surface, model)


if __name__ == "__main__":
    main()
