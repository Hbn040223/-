"""Exercise every frozen refinement on deterministic mock features, no GPU required."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src/wht_tiles"))
import fast_c
import stable_maps
import surface_maps
import diagnose_c


class Routes(unittest.TestCase):
    def test_all_frozen_routes(self):
        rng=np.random.default_rng(1337)
        recipes=json.loads((ROOT/"reports/wht-surface-60/frozen.json").read_bytes())["recipe"]
        rgb=rng.integers(0,256,(280,320,3),dtype=np.uint8)
        refs=[np.roll(rgb,j,0) for j in range(6)]
        prints=[fast_c.focus_maps.grey(t).astype(np.uint8) for t in refs]
        base=rng.random(rgb.shape[:2],dtype=np.float32)
        tile=rng.random(base.shape,dtype=np.float32)
        coarse=rng.random((21,24),dtype=np.float32)
        for group in [*recipes,None]:
            parts=(.38,group,base,rgb,coarse,rgb,refs,list(range(6)))
            with self.subTest(group=group),patch.object(stable_maps,"local_map",side_effect=lambda *a:tile.copy()),patch.object(surface_maps,"raw_predictions",return_value=parts),patch.object(stable_maps,"raw_predictions",return_value=parts):
                s,m=surface_maps.predict(None,None,recipes,prints)
                r,n=fast_c.predict(None,None,recipes,prints)
                self.assertEqual(s,r)
                np.testing.assert_array_equal(m,n)

    def test_ties(self):
        ap,f=diagnose_c.pr([[0.5,0.5]],[[0.5,0.25]])
        self.assertAlmostEqual(ap,2/3)
        self.assertAlmostEqual(f,.8)
