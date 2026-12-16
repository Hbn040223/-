from pathlib import Path
from unittest import TestCase
from unittest.mock import patch
import sys

import cv2
import numpy as np
from skimage.transform import resize

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src/wht_tiles"))
import integrated12 as entry
import shortcrack
from match8_local import variants


class IntegratedTests(TestCase):
    def setUp(self):
        rng = np.random.default_rng(12)
        self.rgb = rng.integers(0,256,(400,657,3),dtype=np.uint8)
        self.heat = rng.random((400,657),dtype=np.float32)*.4

    def test_unrelated_products_preserve_native_map(self):
        for route in (None,"chip1","iron_lattice","webbing"):
            self.assertIs(entry.refine_route(route,self.heat,self.rgb),self.heat)

    def test_previous_refinements_are_unchanged(self):
        for group in ("infusion_bottle_bottom5","ceramic_wafer","air_conditioner_filter"):
            actual = entry.refine_route(group,self.heat,self.rgb)
            expected = shortcrack.refine(group,self.heat,self.rgb)
            np.testing.assert_array_equal(actual,expected)
            self.assertEqual(actual.shape,self.heat.shape)
            self.assertTrue(np.isfinite(actual).all() and 0<=actual.min()<=actual.max()<=1)

    def test_ceramic_uses_protected_path(self):
        with patch.object(shortcrack,"protect_grid",side_effect=lambda h,rgb:h) as call:
            entry.refine_route("ceramic_wafer",self.heat,self.rgb)
        call.assert_called_once()

    def test_wafer_matches_archived_resize_and_joint_map(self):
        for pixels,heat in ((self.rgb,self.heat),(self.rgb.transpose(1,0,2),self.heat.T)):
            h,w = heat.shape
            shape = tuple(round(n*512/max(h,w)) for n in (h,w))
            grid = resize(heat.astype("d"),shape,order=1,anti_aliasing=False,
                          preserve_range=True).clip(0,1).astype("f")
            expected = dict(variants("wafer2",np.zeros_like(grid),grid,pixels))["joint"]
            out = entry.refine_route("wafer2",np.zeros_like(heat),pixels,heat)
            np.testing.assert_array_equal(out,cv2.resize(expected,(w,h)))
            self.assertEqual(out.dtype,np.float32)
        with self.assertRaises(ValueError):
            entry.refine_route("wafer2",self.heat,self.rgb)
        with self.assertRaises(ValueError):
            entry.refine_route("wafer2",self.heat,self.rgb,self.heat.T)
