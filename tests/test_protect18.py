import sys
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src/wht_tiles"))
from protect18 import METHODS,NORMALIZER,maps,risk,retention


class ProtectionTests(TestCase):
    def test_three_independent_risks(self):
        base = dict(pixel_ap=.60,pixel_f1=.59,pixel_aupro=.93)
        record = dict(metrics=dict(base=base,joint=base.copy()),
                      counts={m:{"70":{"normal":25}} for m in ("base","joint")})
        self.assertEqual(risk(record),[])
        record["counts"]["joint"]["70"]["normal"] = 51
        self.assertEqual(risk(record),["normal_fp"])
        record["metrics"]["joint"]["pixel_aupro"] = .90
        record["metrics"]["joint"]["pixel_ap"] = .59
        self.assertEqual(risk(record),["coverage","normal_fp"])
        record["metrics"]["joint"]["pixel_f1"] = .56
        self.assertEqual(risk(record),["coverage","normal_fp","both_down"])

    def test_protected_and_unknown_routes_use_original(self):
        raw = np.full((75,69),.2,dtype="f")
        for route in ("guarded",None):
            for method in METHODS[2:]:
                out = maps(raw,None,route,{"guarded":None},{"guarded"},(method,))
                self.assertIs(out[method],raw)
        with self.assertRaises(ValueError):
            maps(raw,None,None,{},set(),("typo",))

    def test_peak_shape(self):
        rgb = np.full((256,256,3),128,dtype="u1")
        heat = np.zeros(rgb.shape[:2],dtype="f")
        heat[125,125] = .8
        self.assertEqual(retention(heat,rgb),0)
        heat[100:160,100:160] = .6
        self.assertEqual(retention(heat,rgb),1)

    def test_single_path_is_identical_to_comparison(self):
        rgb = np.full((512,320,3),90,dtype="u1")
        raw = np.zeros((512,320),dtype="f")
        raw[50:54,180:183] = .4
        before = raw.copy()
        bank = {"item":None}
        with patch("protect18.evidence",return_value=np.full(rgb.shape,.3,dtype="f")):
            for rules in (set(),{"item"}):
                group = maps(raw,rgb,"item",bank,rules)
                for method in METHODS:
                    single = maps(raw,rgb,"item",bank,rules,(method,))[method]
                    np.testing.assert_array_equal(group[method],single)
                    self.assertTrue(np.isfinite(single).all() and 0<=single.min()<=single.max()<=1)
                np.testing.assert_allclose(group["compact"],NORMALIZER*raw,atol=1e-7)
        np.testing.assert_array_equal(before,raw)
