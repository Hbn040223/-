"""Independent checks for curved-line detection, preservation and group evaluation."""
from pathlib import Path
import sys
from unittest import TestCase
from unittest.mock import patch
import cv2
import numpy as np
from sklearn.metrics import average_precision_score

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src/wht_tiles"))
import shortcrack as sc
import shortcrack_metrics as sm
from structure_refine import crack


class Protection(TestCase):
    def test_high_confidence_long_route_unchanged(self):
        h=np.zeros((128,128),"f")
        h[10:95,65:67]=.4
        with patch.object(sc,"component_evidence",side_effect=AssertionError("extra processing")):
            np.testing.assert_array_equal(sc.protect_grid(h,None),crack(h))

    def test_blank_no_change_and_other_routes(self):
        rgb=np.ones((300,300,3),np.uint8)*100
        h=np.full((100,100),.02,np.float32)
        np.testing.assert_array_equal(sc.protect_grid(h,rgb),crack(h))
        self.assertIs(sc.refine("not-a-ceramic",h,rgb),h)

    def test_strong_long_and_short_in_one_image(self):
        h=np.zeros((110,128),"f")
        h[10:95,65:67]=.4
        h[18:27,14:24]=.08
        rgb=np.full((330,384,3),100,np.uint8)
        cv2.polylines(rgb,[np.array([[50,70],[62,70],[67,64]],np.int32)],False,(84,84,84),2)
        protected,boost=sc.protect_grid(h,rgb,return_control=True)
        np.testing.assert_array_equal(protected,crack(h))
        np.testing.assert_array_equal(boost,crack(h))

    def test_other_structure_routes_pass_through(self):
        rgb=np.full((156,174,3),100,np.uint8)
        h=np.random.default_rng(8).random((156,174),dtype=np.float32)
        for k in (sc.previous.BOTTLE,sc.previous.FILTER):
            with self.subTest(k=k),patch.object(sc,"protect_grid",side_effect=AssertionError(k)):
                np.testing.assert_array_equal(sc.refine(k,h,rgb),sc.previous.refine(k,h,rgb))

    def test_shape_rejects_dot_and_edge(self):
        gray=np.full((120,120),100,np.uint8)
        gray[:10]=5
        cv2.circle(gray,(52,30),5,72,-1)
        cv2.polylines(gray,[np.array([[50,70],[62,70],[67,64]],np.int32)],False,84,2)
        d,q=sc.component_evidence(gray)
        self.assertFalse(d[:50].any())
        self.assertGreater(np.count_nonzero(q[60:80]),20)
        self.assertTrue((q<=d*.10001).all())

    def test_local_curve_and_weak_semantic_support(self):
        rgb=np.full((300,300,3),100,np.uint8)
        cv2.polylines(rgb,[np.array([[50,70],[62,70],[67,64]],np.int32)],False,(84,84,84),2)
        h=np.zeros((100,100),"f")
        np.testing.assert_array_equal(sc.protect_grid(h,rgb),h)
        h[18:27,14:24]=.08
        orig=h.copy()
        result,control=sc.protect_grid(h,rgb,return_control=True)
        np.testing.assert_array_equal(h,orig)
        np.testing.assert_array_equal(sc.protect_grid(h,rgb),result)
        self.assertGreater(result.max(),crack(h).max())
        self.assertTrue((control>=result-1.e-6).all())
        self.assertTrue(np.isfinite(result).all() and 0<=result.min()<=result.max()<=1)
        x=sc.refine(sc.previous.CERAMIC,cv2.resize(h,(300,300)),rgb)
        self.assertEqual(x.shape,rgb.shape[:2])


class Subsets(TestCase):
    def test_disconnected_fragments_not_long(self):
        m=np.zeros((128,128),bool)
        self.assertEqual(sm.group_mask(m),"normal")
        m[1,2:12]=True
        self.assertEqual(sm.group_mask(m),"micro")
        m[100,12:36]=True
        self.assertEqual(sm.group_mask(m),"middle")
        m[100,36]=True
        self.assertEqual(sm.group_mask(m),"long")

    def test_positives_and_normal_pool(self):
        groups=["normal","micro","long","middle","normal"]
        ids=sm.subsets(groups)
        self.assertEqual(ids["long"],[0,2,4])
        self.assertEqual(ids["micro"],[0,1,4])
        self.assertEqual(ids["all"],list(range(5)))

    def test_ties_and_normal_inclusion(self):
        a=np.array([[[0,1],[1,1]],[[1,2],[1,2]]])
        m=np.array([[[0,0],[0,0]],[[1,1],[0,0]]],bool)
        self.assertIsNone(sm.single_ap(a[0],m[0]))
        self.assertAlmostEqual(sm.single_ap(a,m),average_precision_score(m.ravel(),a.ravel()))
        r=sm.at70(a,m)
        self.assertEqual((r["tp"],r["fp"],r["normal_fp"]),(2,5,3))

    def test_pixel_pool_with_normal_cases_and_ties(self):
        rng=np.random.default_rng(5)
        a=rng.integers(0,128,size=(9,44,51)).astype("f")/128
        masks=np.zeros(a.shape,dtype=bool)
        masks[:3,11:13,16:19]=True
        self.assertAlmostEqual(sm.single_ap(a,masks),
                               average_precision_score(masks.ravel(),a.ravel()))
        self.assertIsNone(sm.single_ap(a[-1],masks[-1]))
        r=sm.at70(a,masks)
        for value in np.unique(a[masks]):
            if value>r["threshold"]:
                self.assertLess((a[masks]>=value).mean(),.7)
        self.assertGreaterEqual(r["tp"]/masks.sum(),.7)
        self.assertEqual(r["normal_fp"],int((a[3:]>=r["threshold"]).sum()))
