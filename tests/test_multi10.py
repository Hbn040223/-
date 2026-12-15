"""Independent checks on adaptive weights, duplicate handling, and scoring."""
from pathlib import Path
from unittest import TestCase
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src/wht_tiles"))
from multi10_distance import distinct, distances, image_gate, variants
from multi10_score import diagnostics


class MultiReference(TestCase):
    def test_frozen_and_adaptive_weights(self):
        x = torch.tensor([[.10,.11,.12],[.10,.40,.41],[.10,.20,.50]],dtype=torch.float64)
        y,stats = variants(2*x,[0,1,2],[.9,.8,.7],.02)
        torch.testing.assert_close(y[0],x[:,0])
        torch.testing.assert_close(y[1],x.mean(1))
        torch.testing.assert_close(y[2],(x[:,0]+x.mean(1))/2)
        expected = torch.tensor([.2,.30/.34,.1/.72],dtype=x.dtype)
        torch.testing.assert_close(y[3],x[:,0]+expected*(x.mean(1)-x[:,0]))
        torch.testing.assert_close(y[6],x.mean(1))
        self.assertAlmostEqual(stats[0],float(expected.mean()))
        self.assertTrue(torch.all((y[3:6]>=y[0]) & (y[3:6]<=y[1])))

    def test_identity_gate_and_similarity_of_third(self):
        self.assertLess(image_gate([.97,.85,.84]),image_gate([.97,.85,.72]))
        d = torch.tensor([[.1,.7,.71],[.7,.1,.71]])
        y,_ = variants(d,[0,1,2],[.97,.85,.84],.01)
        self.assertLess(y[4,0],y[3,0])
        self.assertEqual(y[4,0],y[5,0])
        self.assertEqual(y[5,1],y[3,1])
        self.assertGreater(y[5,1],y[4,1])

    def test_train_duplicates_leave_image_score_untouched(self):
        ids = distinct(["A","A","B","C"])
        self.assertEqual(ids,[0,2,3])
        d = torch.tensor([[.1,.1,.3,.5]])
        y,_ = variants(d,ids,[.9,.9,.8,.7],.001)
        self.assertAlmostEqual(y[1,0].item(),.15)
        self.assertAlmostEqual(y[6,0].item(),.25/3)
        short,_ = variants(d,[0,2],[.9,.9,.8,.7],.001)
        torch.testing.assert_close(short[:6],y[:1].expand(6,-1))
        torch.testing.assert_close(short[6],y[6])
        tied,_ = variants(torch.zeros(1,3),[0,1,2],[1.,1.,1.],1.e-8)
        self.assertTrue((tied==0).all())

    def test_per_image_maximum_matches_direct_search(self):
        rng = torch.Generator().manual_seed(555)
        q = torch.randn(790,32,generator=rng)
        keys = torch.randn(4,9,32,generator=rng)
        bias = torch.rand(790,1,generator=rng)
        exact = 1+bias-torch.stack([(q@k.T).max(1).values for k in keys],1)
        torch.testing.assert_close(distances(q,bias,keys),exact)

    def test_missed_and_normal_pixels(self):
        mask = np.ones((2,5),dtype=bool)
        scores = np.arange(10).reshape(2,5).astype("f")
        info = (np.ones(mask.shape,dtype=np.int32),np.array([10]))
        r = diagnostics([scores,scores],[mask,~mask],[info,None])
        self.assertEqual((r["threshold"],r["tp"],r["normal_fp"],r["fp"]),(3,7,7,7))
        self.assertEqual(r["sizes"],[[7,10],[0,0],[0,0]])
