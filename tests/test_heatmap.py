"""Regression checks for heatmap diagnostics and image-only inference."""
from pathlib import Path
import sys
from unittest import TestCase
import numpy as np
from sklearn.metrics import average_precision_score

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src/wht_tiles"))
from heatmap_analysis import ap,fp_breakdown,rank_diagnostics
from structure_refine import refine,grid,PRODUCTS,BOTTLE,FILTER,CERAMIC
from view_heatmap import _pack


class Geometry(TestCase):
    def test_unknown_route_returns_unmodified_reference(self):
        h=np.ones((13,40),"f")
        for group in (None,"unseen","chip1"):
            self.assertIs(refine(group,h,None),h)

    def test_native_shape_range_and_repeatability(self):
        self.assertEqual(grid((3170,2725)),(512,440))
        self.assertEqual(grid((1000,800)),(512,410))
        rng=np.random.default_rng(11)
        h=rng.random((271,403),dtype="f")
        rgb=rng.integers(0,256,(*h.shape,3),np.uint8)
        before=h.copy()
        for group in PRODUCTS:
            a=refine(group,h,rgb)
            self.assertEqual(a.shape,h.shape)
            self.assertTrue(0<=a.min() and a.max()<=1)
            np.testing.assert_array_equal(a,refine(group,h,rgb))
            np.testing.assert_array_equal(h,before)
            self.assertFalse(refine(group,np.zeros_like(h),rgb).any())

    def test_line_support_and_particle_locality(self):
        h=np.zeros((512,512),"f")
        h[50:160,70]=.4
        h[100,200]=.4
        y=refine(CERAMIC,h,None)
        self.assertGreater(y[100,70],y[100,200]*2)
        np.testing.assert_allclose(refine(CERAMIC,h.T,None).T,y,atol=1e-6)
        h.fill(0)
        h[90:111,90:111]=.1
        h[200:400,200:400]=.1
        y=refine(BOTTLE,h,None)
        self.assertGreater(y[100,100],y[300,300])

    def test_tilt_increases_local_support(self):
        y,x=np.indices((512,512))
        x=x.copy()
        x[155:270,155:270]+=y[155:270,155:270]//3
        img=np.repeat((np.sin(.7*x)*80+128).astype(np.uint8)[...,None],3,axis=2)
        h=np.full(x.shape,.1,np.float32)
        s=refine(FILTER,h,img)
        self.assertGreater(s[205,205],s[350,350]*1.5)


class Ranking(TestCase):
    def test_viewer_uses_same_location_and_original_scores(self):
        mask=np.zeros((7,11),bool)
        mask[2,3:6]=True
        a=np.zeros(mask.shape,"f")
        a[mask]=.5
        b=a.copy()
        b[2,4]=.1
        b[5,7]=.75
        record=dict(category=CERAMIC,image="case",rgb=np.zeros((*mask.shape,3),np.uint8),
                    mask=mask,base=a,old=b,new=a,prob=b)
        packed=_pack(record)
        self.assertEqual((packed["defect"],packed["peak"]),([4,2],[7,5]))
        self.assertEqual(packed["rows"][1]["above"],1)
        self.assertEqual(packed["scale"],.75)
        with self.assertRaises(ValueError):
            _pack(dict(record,new=a[:4]))

    def test_ties_and_multiple_images(self):
        rng=np.random.default_rng(2)
        a=rng.integers(0,8,(4,8,9)).astype(float)/8.
        mask=rng.random(a.shape)>.8
        area=ap(a,mask)
        self.assertAlmostEqual(area,average_precision_score(mask.ravel(),a.ravel()))
        with self.assertRaises(ValueError):
            ap(a,np.zeros_like(mask))

    def test_partition_at_recall(self):
        a=np.zeros((2,16,16),"f")
        m=np.zeros_like(a,bool)
        m[1,4,4]=True
        a[1,4,4:6]=.8
        a[0,0,0]=a[1,11,12]=.9
        d=fp_breakdown(a,m)
        self.assertEqual((d["tp"],d["fp"],d["near"],d["normal"],d["distant"]),(1,3,1,1,1))

    def test_flat_gate_does_not_reorder(self):
        a=np.linspace(.01,.99,120).reshape(2,6,10)
        m=np.zeros_like(a,bool)
        m[1,4:,2:4]=True
        b=.75*a
        d=rank_diagnostics(a,np.full_like(a,.5),b,m)
        self.assertAlmostEqual(d["images"][0]["delta"],0.)
        self.assertAlmostEqual(d["defects"]["retention"],.75)
        self.assertAlmostEqual(d["false_alarms"]["retention"],.75)
        self.assertAlmostEqual(d["scale_removed"],ap(a,m))
