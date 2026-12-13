import unittest
from pathlib import Path
import sys
import numpy as np
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src/wht_tiles'))
import focus_maps as fm
import tiled_match
from operators_c import Operators


class OperatorTests(unittest.TestCase):
    def setUp(self):
        self.pool=ThreadPoolExecutor(4)
        self.addCleanup(self.pool.shutdown)
        self.ops=Operators(self.pool,'exact')
        rng=np.random.default_rng(22)
        self.rgb=rng.integers(0,256,(153,171,3),dtype=np.uint8)
        self.refs=[rng.integers(0,256,(153+i,171,3),dtype=np.uint8) for i in range(6)]

    def test_selected(self):
        np.testing.assert_array_equal(fm.particle(self.rgb)['valley'],
                                      fm.particle(self.rgb,valley_only=True)['valley'])
        refs=[fm.grey(x).astype('uint8') for x in self.refs]
        np.testing.assert_array_equal(fm.missing(self.rgb,refs)['axis'],
            fm.missing(self.rgb,refs,axis_only=True,pool=self.pool)['axis'])

    @unittest.skipUnless((ROOT/'vendor/experiments/vit_ad/local_match.py').exists(),'requires pinned vendor')
    def test_shared(self):
        from rebuild_c import verify_source
        verify_source()
        import local_match as lm
        from tile_bank import tile_inputs
        np.testing.assert_array_equal(self.ops.tiles(self.rgb),tile_inputs(self.rgb))
        weight=lm.color_weight(self.rgb,self.refs)
        np.testing.assert_array_equal(self.ops.color(self.rgb,self.refs),weight)
        np.testing.assert_array_equal(lm.refine_smooth_surface(self.rgb,weight,self.refs),
                                      self.ops.smooth(self.rgb,weight,self.refs))
        np.testing.assert_array_equal(tiled_match.dark_signal(self.rgb),
                                      tiled_match.dark_signal(self.rgb,self.ops.small))
