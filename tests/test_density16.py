from pathlib import Path
import sys
from unittest import TestCase
from unittest.mock import patch
from types import SimpleNamespace
import cv2
import numpy as np
import torch
from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src/wht_tiles"))
from density16_features import features,sample
from density16 import METHODS,FLOOR,fit,calibrate,energies,evidence,combine,apply
import agreement16
import density16


class NormalDensityTests(TestCase):
    def test_only_train_good(self):
        with self.assertRaises(AssertionError):
            sample((Path("category/test/good/010.png"),8,12))

    def test_conditional_energy_matches_one_diagonal_component(self):
        x = torch.arange(36,dtype=torch.float32).reshape(3,12)/8
        model = torch.zeros(1,12),torch.ones(1,12),torch.ones(1)
        e = energies(x,model)
        torch.testing.assert_close(e[:,0],x[:,:10].square().sum(1)*.5)
        torch.testing.assert_close(e[:,1],e[:,0])
        torch.testing.assert_close(e[:,2],x[:,3:8].square().sum(1)*.5)

    def test_flat_input_and_unseen_appearance(self):
        image = np.full((44,64,3),120,dtype="u1")
        x = torch.from_numpy(features(image).reshape(-1,12))
        model = fit(x,42,k=4,steps=3)
        self.assertTrue((model[1]>=torch.tensor(FLOOR).square()).all())
        torch.testing.assert_close(model[2].sum(),torch.tensor(1.))
        params = (*model,calibrate(x,model))
        a = evidence(image,params)
        image[20:25,25:30] = 0
        b = evidence(image,params)
        self.assertTrue(np.isfinite(a).all() and np.isfinite(b).all())
        self.assertGreater(b[22,27,1],a[22,27,1])

    def test_output_size_bounds_and_no_mutation(self):
        rng = np.random.default_rng(31)
        raw = rng.random((128,64),dtype="f")
        copy = raw.copy()
        signal = rng.uniform(-1,1,(97,47,3)).astype("f")
        for method in METHODS:
            result = combine(raw,signal,method)
            self.assertEqual(raw.shape,result.shape)
            self.assertTrue(np.isfinite(result).all() and 0<=result.min()<=result.max()<=1)
        self.assertIs(combine(raw,signal,"base"),raw)
        np.testing.assert_array_equal(raw,copy)
        np.testing.assert_allclose(apply(raw,None,None,{},"spatial"),raw*np.exp(-.3),rtol=1e-6)
        with self.assertRaises(ValueError):
            combine(raw,signal,"unknown")

    def test_relative_correction_preserves_ranking_on_constant_evidence(self):
        heat = np.linspace(.1,.9,100,dtype="f").reshape(10,10)
        signal = np.full((24,30,3),.7,dtype="f")
        np.testing.assert_allclose(combine(heat,signal,"relative"),heat*np.exp(-.3),rtol=1e-6)

    def test_agreement_is_bounded_and_prefers_aligned_evidence(self):
        h = np.zeros((50,62),"f")
        h[19:31,22:37] = 1
        # The 5x5 mean mixes the edges of a small hot region with the background.
        self.assertTrue(.08 < agreement16.strength(h,h) < .32)
        large = np.zeros((100,124),"f")
        large[30:50,50:70] = 1
        self.assertAlmostEqual(agreement16.strength(large,large),.32)
        self.assertAlmostEqual(agreement16.strength(h,1-h),.08)
        self.assertAlmostEqual(agreement16.strength(h,h*0),.08)

    def test_shared_and_direct_paths(self):
        rng = np.random.default_rng(16)
        source = rng.integers(0,256,(180,720,3),dtype="u1")
        image = Image.fromarray(source)
        rgb = cv2.resize(source,(512,128),interpolation=cv2.INTER_AREA)
        heat = rng.random((180,720),dtype="f")
        x = torch.from_numpy(features(rgb).reshape(-1,12)[::50].copy())
        model = fit(x,16,k=4,steps=3)
        bank = {"item":(*model,calibrate(x,model))}
        signals = evidence(rgb,bank["item"])
        low = agreement16.grid(heat)
        vote = agreement16.appearance_vote(low,rgb)
        def original(*args,**kwargs):
            return .22,"item",None,heat
        with patch.dict(sys.modules,{"integrated12":SimpleNamespace(predict=original)}):
            for method in METHODS+agreement16.EXTRA:
                if method in METHODS:
                    entry = density16.predict
                    expected = combine(heat,signals,method)
                else:
                    entry = agreement16.predict
                    expected = agreement16.combine_extra(heat,signals,low,vote,method)
                score,actual = entry(None,image,None,None,bank,method)
                self.assertEqual(score,.22)
                np.testing.assert_allclose(actual,expected,atol=1e-7)
                self.assertTrue(np.isfinite(actual).all() and 0<=actual.min()<=actual.max()<=1)
