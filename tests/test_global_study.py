"""Paired maps and class-independent selection."""
import sys
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src/wht_tiles"))
import global_maps as gm
from global_choice import select,CANDIDATES


class GlobalTests(TestCase):
    def test_exact_base_and_isolated_choice(self):
        rng=np.random.default_rng(123)
        x=rng.integers(0,256,(85,129,3),dtype=np.uint8)
        thumb=x[::2,::2].copy()
        coarse=rng.random((12,21),dtype="f")
        base=rng.random(x.shape[:2],dtype="f")
        tile=rng.random(base.shape,dtype="f")
        parts=(.43,"webbing",base,x,coarse,thumb,[thumb]*6,[])
        def provide(model,features,keys):
            for k in keys:
                yield k,{"baseline":base,"tiles":tile}[k]
        with patch.object(gm,"raw_predictions",return_value=parts),patch.object(gm,"generate",side_effect=provide):
            score,g,maps=gm.evaluate_image(None,x,{},[],set(gm.ALL))
            result=dict(maps)
            self.assertIs(result["previous"],base)
            self.assertEqual(set(result),set(gm.ALL))
            for k in gm.ALL:
                actual,field=gm.predict(None,x,{"recipe":{},"selected":k},[])
                self.assertEqual(score,actual)
                np.testing.assert_array_equal(field,result[k])
                self.assertEqual(field.shape,x.shape[:2])
                self.assertTrue(np.isfinite(field).all() and field.min()>=0 and field.max()<=1)

    def test_flat_image(self):
        x=np.full((34,91,3),155,np.uint8)
        m=np.full(x.shape[:2],.5,np.float32)
        for k,delta in gm.modifiers(m,x,[x]*6,m,m,set(gm.ALL)):
            np.testing.assert_allclose(delta,0,atol=.0001,err_msg=k)

    def make(self):
        return {c:{"metrics":{m:dict(pixel_ap=.4,pixel_f1=.5,pixel_aupro=.8)
                      for m in ["previous",*CANDIDATES]}} for c in ["webbing",*map(str,range(29))]}

    def test_single_category_cannot_choose(self):
        data=self.make()
        data["webbing"]["metrics"]["guided"]["pixel_ap"]=.97
        self.assertEqual(select(data)["selected"],"previous")
        for row in data.values():
            row["metrics"]["context"]["pixel_ap"]+=.004
        self.assertEqual(select(data)["selected"],"context")

    def test_f1_guard(self):
        data=self.make()
        for row in data.values():
            row["metrics"]["guided"].update(pixel_ap=.45,pixel_f1=.49)
        d=select(data)
        self.assertEqual(d["selected"],"previous")
        self.assertEqual(d["challenger"],"guided")
