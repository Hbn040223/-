"""Load the archived model before running the frozen ceramic validation."""
from pathlib import Path
import os
import sys
import time


def main():
    target = Path.cwd()
    root = target.parent
    base = root / "wht_tiles_55_v1"
    stable = root / "wht_stable60_v1"
    focus = root / "wht_focus60_v2"
    surface = root / "wht_surface60_v3"
    calibration = root / "wht_calibration_v1"
    short = root / "wht_shortcrack_v1"
    structure = root / "wht_structure_v1"
    sys.path[:0] = [str(p) for p in (target, short, structure, calibration, surface, focus, stable, base)]
    os.chdir(base)

    from tile_bank import setup, digest, read
    from tiled_match import TiledMatcher

    setup()
    assert digest(surface / "frozen.json") == "754745f064568a6a3e29c854176c0b7b278f397b25bd78a91646927448344a0b"
    assert digest(short / "summary.json") == "00501c4a5edfd66f65e2532f0d09666910156ce33214964cac20afe2c9c8a595"
    assert digest(calibration / "summary.json") == "bfa67812770f30c5300d19463e5074e3c1f8b617c91aed3a6faa48b5f3e7a6be"
    assert digest(structure / "structure_refine.py") == "80fca10de21998c393d16ee210d34bd848ca376fb27d734665b695318a7f8d12"
    for name, expected in read(short / "summary.json")["config"]["code"].items():
        assert digest(short / name) == expected, name
    for name, expected in read(calibration / "summary.json")["config"]["code"].items():
        assert digest(calibration / name) == expected, name
    for folder in (base, stable, focus, surface):
        config = read(folder / ("trial/selection.json" if folder == base else "frozen.json"))["config"]
        for name, expected in config["code"].items():
            assert digest(folder / name) == expected, name

    print("Loading frozen detector", flush=True)
    detector = TiledMatcher()
    print("Detector loaded", flush=True)
    deadline = time.monotonic() + 3600
    while not (target / "frozen.json").exists():
        if time.monotonic() > deadline:
            raise TimeoutError("No frozen validation manifest")
        time.sleep(4)
    from validate_shortcrack import run
    run(target, surface, detector)


if __name__ == "__main__":
    main()
