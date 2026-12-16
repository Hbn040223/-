"""Load the 60.753 recipe from an explicitly paired local bank."""
from pathlib import Path
from contextlib import ExitStack
import argparse
import sys
import os
import json
import cv2
import numpy as np
import torch
from PIL import Image

import tile_bank as tb
from rebuild_c import verify_source, ROOT
from focus_maps import normal_prints
import surface_maps
import fast_c

FROZEN = ROOT/"reports/wht-surface-60/frozen.json"
RECIPE_HASH = "754745f064568a6a3e29c854176c0b7b278f397b25bd78a91646927448344a0b"


class Runtime:
    def __init__(self, bank, data):
        verify_source()
        from vit_ad import Detector
        if tb.digest(FROZEN)!=RECIPE_HASH:
            raise ValueError("Frozen recipe changed")
        self.recipe = tb.read(FROZEN)["recipe"]
        self.templates = normal_prints(data)
        if any(t is None for t in self.templates):
            raise ValueError("Missing nameplate templates")
        model = torch.load(bank/"tiles.pt", map_location="cpu",weights_only=True,mmap=True)
        meta = model["metadata"]
        self.parent = tb.digest(bank/"model.pt")
        order = tb.digest(bank/"references.json")
        if (meta["parent"],meta["order"],meta["dimension"],meta["side"],meta["taps"]) != (
                self.parent,order,tb.DIM,tb.SIDE,list(tb.TAPS)):
            raise ValueError("Mixed checkpoint or reference order")
        self.groups = [Path(p).parts[0] for p in tb.read(bank/"references.json")]
        self.detector = Detector(bank/"model.pt","cuda")
        self.grids = model["grids"]
        if not (len(self.groups)==len(self.grids)==len(model["bank"])==
                len(self.detector.matcher.descriptions)==meta["references"]>=12):
            raise ValueError("Reference count mismatch")
        if 'nameplate7' in self.groups and not self.templates:
            raise ValueError('Missing normal prints')
        self.bank = [b.cuda() for b in model["bank"]]
        self.projection = model["projection"].cuda()

    def predict(self,image,fast=False):
        fn = fast_c.predict if fast else surface_maps.predict
        return fn(self,image,self.recipe,self.templates)


def setup():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this implementation")
    fraction = float(os.environ.get('TEAM_C_MEMORY_FRACTION', '.20'))
    if not 0 < fraction <= 1:
        raise ValueError('TEAM_C_MEMORY_FRACTION must be in (0,1]')
    torch.cuda.set_per_process_memory_fraction(fraction,0)


def main():
    p=argparse.ArgumentParser()
    for key in ("bank","data","images","out"):
        p.add_argument("--"+key,type=Path,required=True)
    modes=p.add_mutually_exclusive_group()
    modes.add_argument("--fast",action="store_true")
    modes.add_argument("--operators",choices=("exact","fp16","triton","pipeline"),
                       help="Parallel path. fp16 and triton are approximate experiments.")
    a=p.parse_args()
    setup()
    paths=sorted(a.images.glob("*.png"))
    if not paths:
        p.error("No input PNGs")
    a.out.mkdir(parents=True,exist_ok=False)
    maps=a.out/"pred_maps/test"
    maps.mkdir(parents=True)
    rt=Runtime(a.bank,a.data)
    with ExitStack() as stack:
        if a.operators:
            from operators_c import Candidate
            rt=Candidate(rt,a.operators)
            stack.callback(rt.close)
        predictions={}
        for path in paths:
            with Image.open(path) as im:
                score,heat=rt.predict(im,a.fast or bool(a.operators))
                if heat.shape!=(im.height,im.width) or not np.isfinite(heat).all() or not 0<=score<=1:
                    raise ValueError(path)
            dst=maps/(path.stem+".npy")
            np.save(dst,heat,allow_pickle=False)
            predictions["test/"+path.name]=dict(anomaly_score=score,anomaly_map=dst.relative_to(a.out).as_posix())
    tb.write(a.out/"pred.json",predictions)


if __name__=="__main__":
    main()
