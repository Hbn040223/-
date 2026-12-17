import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src/wht_tiles"))
import agreement16
from run_density16_holdout import METHODS,evaluate_sample


class DensityHoldoutTests(TestCase):
    def test_shared_output_matches_both_frozen_entries(self):
        rng = np.random.default_rng(17)
        image = Image.fromarray(rng.integers(0,256,(177,552,3),dtype="u1"))
        raw = rng.random((177,552),dtype="f")
        grid = agreement16.grid(raw)
        mask = np.zeros_like(grid,dtype=bool)
        mask[12:18,25:30] = True
        bank = {"test":(torch.zeros(2,12),torch.ones(2,12),torch.full((2,),.5),
                       torch.tensor([[1.,1.,1.],[6.,7.,8.],[10.,11.,12.]]))}
        for group in ("test",None):
            modules = {"integrated12":SimpleNamespace(predict=lambda *a,**kw:(.12,group,raw,raw)),
                       "stability_study":SimpleNamespace(truth=lambda *args:mask)}
            with patch.dict(sys.modules,modules):
                checks = {name:agreement16.predict(None,image,None,None,bank,name)[1]
                          for name in METHODS[1:]}
                gt,near,fields = evaluate_sample({},image,raw,checks,group,bank)
                self.assertTrue(near.any() and not (near & gt).any())
                np.testing.assert_array_equal(fields["base"],grid)
                for name in checks:
                    np.testing.assert_array_equal(fields[name],agreement16.grid(checks[name]))
