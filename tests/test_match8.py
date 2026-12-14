from pathlib import Path
import sys
import unittest
import numpy as np
import torch
from torch.nn.functional import normalize

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src/wht_tiles"))
from match8_maps import nearest,repeat_weight
from match8_local import axial_response,localize


class Matching(unittest.TestCase):
    def test_both_coordinate_terms_and_padding(self):
        rng = torch.Generator().manual_seed(21)
        query = normalize(torch.randn((9,8),generator=rng),dim=-1)
        xy = torch.rand((9,2),generator=rng)-.5
        features = normalize(torch.randn((2,5,8),generator=rng),dim=-1)
        points = torch.rand((2,5,2),generator=rng)-.5
        keys = torch.zeros(2,6,12)
        keys[:,:5,:8] = features
        keys[:,:5,-4:-2] = points*(2*.4)**.5
        keys[:,:5,-1] = -.4*points.square().sum(-1)
        keys[:,5,-1] = -10
        before = keys.clone()
        for cost in (.4,.05,0.):
            similarity = query @ features.reshape(-1,8).T
            penalty = torch.cdist(xy,points.reshape(-1,2)).square()*cost
            expected = .5*(1-(similarity-penalty).amax(1))
            torch.testing.assert_close(nearest(query,xy,keys,.4,cost),expected)
        torch.testing.assert_close(before,keys)
        # Even a negative match must beat padding when position cost is zero.
        keys[:,:5,:8] = -query[0]
        self.assertAlmostEqual(nearest(query,xy,keys,.4,0.)[0].item(),1.,places=6)

    def test_distributed_repeats_and_local_exclusion(self):
        features = torch.eye(144)
        self.assertTrue((repeat_weight(features,(12,12))==1).all())
        features[:,:] = features[0].clone()
        self.assertTrue((repeat_weight(features,(12,12))>=.649).all())
        self.assertAlmostEqual(repeat_weight(features,(12,12))[0].item(),.65,places=5)
        self.assertTrue((repeat_weight(features[:64],(8,8))==1).all())


class WaferRefinement(unittest.TestCase):
    def test_line_suppression_and_peak_preservation(self):
        field = np.zeros((64,64),dtype=np.float32)
        field[:,8] = .06
        field[16,:] = .08
        field[16,8] = .45
        corrected = axial_response(field)
        np.testing.assert_allclose(corrected[[0,16],[8,0]],[.015,.02],atol=1e-6)
        self.assertGreater(corrected[16,8],.38)
        self.assertTrue(np.all((corrected>=.25*field)&(corrected<=field)))
        np.testing.assert_array_equal(axial_response(field.T),corrected.T)

    def test_dark_spot_needs_bright_surround_and_matching_evidence(self):
        rgb = np.full((64,64,3),255,dtype=np.uint8)
        rgb[30:34,30:34] = 20
        field = np.full((64,64),.06,dtype=np.float32)
        result = localize("wafer2",field,rgb)
        self.assertGreater(result[32,32],.25)
        self.assertEqual(result[8,8],field[8,8])
        np.testing.assert_array_equal(localize("wafer2",field*0,rgb),field*0)
        np.testing.assert_array_equal(localize("wafer2",field,rgb//2),field)
