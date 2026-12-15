from pathlib import Path
import sys
from unittest import TestCase

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src/wht_tiles"))
from layers11_fusion import fuse_layers
from layers11_bank import CaptureSix,scale_pair


class SeparateLayers(TestCase):
    def test_capture_preserves_original_output(self):
        class Encoder:
            def token_layers(self,x,taps):
                return (x,x+1,x+3)
        x = torch.arange(12,dtype=torch.float32).reshape(1,4,3)
        wrapper = CaptureSix(Encoder())
        result = wrapper.token_layers(x,(6,9,12))
        self.assertIs(result[0],x)
        torch.testing.assert_close(result[2],x+3)
        torch.testing.assert_close(wrapper.patch,torch.nn.functional.normalize(x[0,1:],dim=-1))

    def test_independent_distances_and_fine_only(self):
        rng = np.random.default_rng(88)
        x,y = rng.random((2,20,31),dtype=np.float32)
        a,b = x.copy(),y.copy()
        coarse,_ = fuse_layers(x,y,.8,False)
        fine,_ = fuse_layers(x,y,.8,True)
        np.testing.assert_array_equal(x,a)
        np.testing.assert_array_equal(y,b)
        np.testing.assert_array_equal(coarse[0],a)
        np.testing.assert_allclose(coarse[1],.8*b)
        np.testing.assert_allclose(coarse[2],.5*(a+.8*b))
        np.testing.assert_array_equal(coarse[5],a)
        np.testing.assert_array_equal(fine[5],fine[4])
        np.testing.assert_array_equal(coarse[:5],fine[:5])
        self.assertTrue(np.isfinite(fine).all() and 0<=fine.min() and fine.max()<=1)
        self.assertTrue(np.all(np.abs(fine[3]-a)<=np.abs(fine[2]-a)+1e-6))

    def test_safe_flat_and_unconfirmed_spots(self):
        z = np.zeros((8,8),dtype="f")
        self.assertFalse(fuse_layers(z,z,1,True)[0].any())
        bright = z.copy()
        bright[2,2] = 1
        out,_ = fuse_layers(z,bright,1,True)
        self.assertFalse(out[3:].any())
        with self.assertRaises(ValueError):
            fuse_layers(z,bright,0,True)

    def test_scale_with_padding_and_exclusion(self):
        # Three reference directions. Compare only to a different image.
        bank = torch.zeros(3,2,7)
        bank[:,0,:3] = torch.eye(3)
        bank[:,1,-1] = -10
        original = bank.clone()
        alt = bank.clone()
        alt[:,0,:3] *= .5
        alt[:,0,3] = .5
        info = scale_pair(bank,alt,[(0,[1]),(1,[2]),(2,[0])])
        self.assertEqual(info["patches"],3)
        self.assertAlmostEqual(info["ratio"],4/3)
        torch.testing.assert_close(original,bank)
