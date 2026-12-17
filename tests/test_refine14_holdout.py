import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src/wht_tiles"))
import conserve14
import guard14
from run_refine14_holdout import evaluate_sample
from report_refine14_holdout import differences


class HoldoutChecks(TestCase):
    def test_paired_output_matches_two_single_image_paths(self):
        rng = np.random.default_rng(3)
        for shape in ((317,622),(512,400)):
            image = Image.fromarray(rng.integers(0,256,(*shape,3),dtype=np.uint8))
            raw = rng.random(shape,dtype="f")
            mask = np.zeros_like(guard14.grid(raw),dtype=bool)
            modules = {"integrated12":SimpleNamespace(predict=lambda *args:(.12,raw)),
                       "stability_study":SimpleNamespace(truth=lambda *args:mask)}
            with patch.dict(sys.modules,modules):
                checks = {name:module.predict(None,image,None,None,name)[1]
                          for name,module in (("mild",conserve14),("gated",guard14))}
                _,near,fields = evaluate_sample({},image,raw,checks)
                self.assertIsNone(near)
                np.testing.assert_array_equal(fields["base"],guard14.grid(raw))
                for name in checks:
                    np.testing.assert_array_equal(fields[name],guard14.grid(checks[name]))

    def test_class_weight_and_sensitivity(self):
        def row(n,score):
            def vals(v):
                return dict(pixel_ap=v,pixel_f1=v,pixel_aupro=v)
            return dict(n=n,metrics=dict(base=vals(.5),mild=vals(score)))
        records = dict(a=row(32,.49),b=row(4,.65),c=row(13,.52),d=row(2,.70))
        check = differences(records,"mild")
        self.assertEqual((check["improved"],check["declined"]),(3,1))
        self.assertAlmostEqual(check["without_top_two_pp"],.5)
        self.assertAlmostEqual(check["without_tiny_pp"],.5)
