import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src/wht_tiles"))
import fast_c as f


class FastPathTest(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(7)
        self.rgb=rng.integers(0,256,(73,89,3),dtype=np.uint8)
        self.normals=[rng.integers(0,256,(73+i,89,3),dtype=np.uint8) for i in range(6)]

    def test_evidence(self):
        ref=f.stable_maps.evidence(self.rgb,self.normals)
        for key,value in ref.items():
            np.testing.assert_array_equal(value,f.selective_evidence(self.rgb,self.normals,key))

    def test_pit(self):
        np.testing.assert_array_equal(f.surface_maps.burn(self.rgb)["pit"],f.pit(self.rgb))

    def test_combination(self):
        base=self.rgb[:,:,0].astype("f")/255
        values={"value":self.rgb[:,:,1].astype("f")/255}
        for key,m in f.focus_maps.combine(base,values):
            if key!="keep":
                np.testing.assert_array_equal(m,f.selected(base,values,key))
