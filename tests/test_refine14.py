from pathlib import Path
import sys
from unittest import TestCase
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src/wht_tiles"))
import refine14 as r
from guard14 import guarded,GUARDS
from conserve14 import correct,OPTIONS


class EvidenceTests(TestCase):
    def setUp(self):
        rng = np.random.default_rng(2026)
        self.raw = rng.random((244,351),dtype="f")
        self.low = r.grid(self.raw)
        self.rgb = rng.integers(0,256,(*self.low.shape,3),dtype="u1")

    def test_range_shape_identity_and_no_mutation(self):
        original = self.raw.copy()
        for name in r.METHODS:
            v = r.adjust(self.raw,self.low,self.rgb,.08,name)
            self.assertEqual(v.shape,self.raw.shape)
            self.assertTrue(np.isfinite(v).all() and 0<=v.min()<=v.max()<=1)
        self.assertIs(r.adjust(self.raw,self.low,self.rgb,.1,"base"),self.raw)
        np.testing.assert_array_equal(self.raw,original)

    def test_constant_heat_has_no_local_evidence(self):
        low = np.full_like(self.low,.25)
        np.testing.assert_allclose(r.appearance_vote(low,self.rgb),0,atol=1e-6)
        for name in r.METHODS:
            heat = r.adjust(np.zeros_like(self.raw),0*low,self.rgb,0,name)
            self.assertFalse(heat.any())

    def test_peak_uses_upper_tail_without_dividing_by_zero(self):
        low = np.zeros((100,100))
        low[0,0] = 1
        prior,anchor = r.factors(low,.1)
        self.assertAlmostEqual(prior,(.11/1.01)**.5)
        self.assertAlmostEqual(anchor,.25)
        self.assertEqual(r.factors(low*0,1)[1],1.)

    def test_color_evidence_separates_two_textures(self):
        low = np.full((96,128),.02)
        low[:,::4] = .2
        rgb = np.full((96,128,3),240,dtype="u1")
        rgb[:,::4] = 15
        vote = r.appearance_vote(low,rgb)
        self.assertGreater(vote[:,::4].mean(),vote[:,2::4].mean())

    def test_joint_is_exact_composition(self):
        color = r.adjust(self.raw,self.low,self.rgb,.13,"appearance")
        joint = r.adjust(self.raw,self.low,self.rgb,.13,"joint")
        np.testing.assert_array_equal(joint,color*r.factors(self.low,.13)[1])
        with self.assertRaises(ValueError):
            r.adjust(self.raw,self.low,self.rgb,.13,"unexpected")

    def test_guards_leave_zero_evidence_uniformly_scaled(self):
        for method in GUARDS:
            v = guarded(self.raw,self.low,np.zeros_like(self.low,dtype="f"),method)
            np.testing.assert_allclose(v,self.raw*np.exp(-.45),rtol=1e-6)
            zero = guarded(self.raw*0,self.low*0,np.ones_like(self.low),method)
            self.assertFalse(zero.any())

    def test_guard_caps_change_and_downweights_background(self):
        vote = np.full_like(self.low,.45,dtype="f")
        for method in GUARDS:
            out = guarded(self.raw,self.low,vote,method)
            self.assertEqual(out.shape,self.raw.shape)
            self.assertTrue(np.isfinite(out).all() and out.min()>=0 and out.max()<=1)
        a = guarded(self.raw,self.low*0,vote,"gated")
        np.testing.assert_allclose(a,self.raw*np.exp(-.45),rtol=1e-6)

    def test_mild_is_convex_and_midrange_keeps_peak(self):
        vote = np.full_like(self.low,.32,dtype="f")
        unit = self.raw*np.exp(-.45)
        b = guarded(self.raw,self.low,vote,"balanced")
        np.testing.assert_allclose(correct(self.raw,self.low,vote,"mild"),.6*unit+.4*b,rtol=1e-6)
        top = correct(self.raw,np.ones_like(self.low),vote,"midrange")
        np.testing.assert_allclose(top,unit,rtol=1e-6)
        for method in OPTIONS:
            v = correct(self.raw,self.low,vote,method)
            self.assertTrue(np.isfinite(v).all() and v.min()>=0 and v.max()<=1)
