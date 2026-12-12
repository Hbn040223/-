"""Local geometry, fusion, matching and frozen-selection checks."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import types

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src/wht_tiles"))
from tiled_match import METHODS, CaptureCoarse, match, vote, fuse, stitch
from tile_bank import tile_boxes
from run_tiles import choose


def coords(grid,device):
    return torch.stack(torch.meshgrid(*[(torch.arange(n, device=device)+.5)/n-.5 for n in grid],
                                      indexing="ij"),dim=-1).reshape(-1,2)


class Tests(unittest.TestCase):
    def test_stitch_odd_rectangle(self):
        for h,w in [(51,33),(143,517),(512,512),(18,13)]:
            ref=np.random.default_rng(77).random((h,w),dtype=np.float32)
            pieces=[ref[y:Y,x:X] for y,x,Y,X in tile_boxes(h,w)]
            np.testing.assert_allclose(stitch(pieces,h,w),ref,atol=2e-7)

    def test_retrieval_descriptor(self):
        features=tuple(torch.randn(1,31,384) for _ in range(3))
        shim=CaptureCoarse(types.SimpleNamespace(token_layers=lambda x,taps:features))
        self.assertIs(shim.token_layers(None,(6,9,12)),features)
        expected=F.normalize(torch.cat((features[2][:,0],F.normalize(features[0][:,1:].mean(1),dim=-1),
                                       F.normalize(features[1][:,1:].mean(1),dim=-1)),dim=-1),dim=-1)
        self.assertTrue(torch.equal(shim.descriptor,expected))
        self.assertEqual(vote(["a","b","a","b","a","a"]),"a")
        self.assertIsNone(vote(["b","b","b","a","a","a"]))

    def test_matching_against_brute_force(self):
        with patch.dict(sys.modules,{"local_match":types.SimpleNamespace(coordinates=coords)}):
            for shapes in [[(2,3)]*4,[(2,3),(4,3),(3,4),(2,2)]]:
                q=F.normalize(torch.randn(4,6,8),dim=-1)
                b=[F.normalize(torch.randn(4,h*w,8),dim=-1) for h,w in shapes]
                direct=[]
                for k,g in zip(b,shapes):
                    cost=.35*torch.cdist(coords((2,3),"cpu"),coords(g,"cpu")).square()
                    direct.append((1-q@k.transpose(1,2)+cost).amin(-1))
                best=torch.stack(direct,-1).sort(-1).values
                ref=.25*(best[:,:,0]+best[:,:,:3].mean(2))
                torch.testing.assert_close(match(q,(2,3),b,shapes).flatten(1),ref)

    def test_range_and_fixed_control(self):
        rng=np.random.default_rng(1)
        rgb=rng.integers(0,256,size=(33,21,3),dtype=np.uint8)
        base,tile=rng.random((2,33,21),dtype=np.float32)
        masks=fuse(base,tile,rgb,METHODS)
        self.assertEqual(set(masks),set(METHODS))
        for key,m in masks.items():
            self.assertTrue(np.isfinite(m).all() and 0<=m.min() and m.max()<=1)
            np.testing.assert_array_equal(m,fuse(base,tile,rgb,[key])[key])
        np.testing.assert_allclose(masks["fusion"]**2,base*tile,atol=1e-7)

    def test_selection_threshold(self):
        metrics={m:dict(pixel_ap=.2,pixel_f1=.4,pixel_aupro=.6) for m in METHODS}
        metrics["dark"]["pixel_ap"]=.209
        self.assertEqual(choose(metrics),"baseline")
        metrics["dark"]["pixel_ap"]=.25
        self.assertEqual(choose(metrics),"dark")
        metrics["dark"]["pixel_f1"]=.1
        self.assertEqual(choose(metrics),"baseline")
