"""Training independence, token indexing, shrinkage and selection checks."""
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src/wht_tiles"))
import calibration as cal
from calibration_choice import decide


class Calibration(TestCase):
    def test_no_self_duplicates(self):
        desc=torch.eye(4)
        stub=SimpleNamespace(NEIGHBORS=12)
        with patch.dict(sys.modules,{"local_match":stub}):
            ids=cal.retrieve(desc[:1],desc,[0,1,2,3],{0,2})
            self.assertEqual(set(ids.tolist()),{1,3})
            with self.assertRaises(ValueError):
                cal.retrieve(desc[:1],desc,[0],{0})

    def test_observe_counts_images(self):
        store=np.zeros((5,5))
        cal.observe(store,np.array([1,1,2,1]),np.array([[1.,2.,3.,3.],[2.,3.,4.,4.]]))
        np.testing.assert_allclose(store[1],[1,2,3,4,9])
        cal.observe(store,np.array([1]),np.array([[4.],[5.]]))
        mean,var=cal.moments(store[1])
        np.testing.assert_allclose(mean,[3,4])
        np.testing.assert_allclose(var,[1,1])
        self.assertEqual(store[1,0],2)

    def test_shrinkage(self):
        prior=np.array([.2,.3]),np.array([.001,.002])
        mu,var=cal.shrink(np.zeros(5),prior,8)
        np.testing.assert_allclose(mu,prior[0])
        np.testing.assert_allclose(var,prior[1])
        obs=np.array([1,.1,.2,.01,.04])
        lo=cal.shrink(obs,prior,8)[0]
        hi=cal.shrink(obs*90,prior,8)[0]
        self.assertTrue((lo>hi).all())
        store=np.stack([obs,obs*2,obs*np.array([1,2,2,4,4]),np.zeros(5)])
        table,meta=cal.finalize(store,["a","b"],2,np.ones(4,dtype=bool))
        self.assertEqual(meta["observed"],3)
        self.assertTrue((table["table"][:,2:]>0).all())

    def test_winner_and_padding(self):
        gen=torch.Generator().manual_seed(37)
        xy=torch.rand((6,2),generator=gen)-.5
        lm=SimpleNamespace(POSITION_COST=.4,coordinates=lambda shape,device:xy)
        x=torch.rand((1,6,7),generator=gen)
        refs=torch.zeros((6,7,11))
        refs[:,:6,:7]=F.normalize(torch.rand((6,6,7),generator=gen),dim=2)
        refs[:,:6,-4:-2]=xy*(.8**.5)
        refs[:,:6,-1]=-.4*(xy**2).sum(-1)
        refs[:,6,-1]=-10.
        ids=torch.tensor([4,2,3,0])
        with patch.dict(sys.modules,{"local_match":lm}):
            raw,cells=cal.patch_distances(x,(2,3),ids,torch.eye(7),refs)
        brute=1-F.normalize(x[0],dim=-1)@refs[ids,:,:7].transpose(1,2)
        brute[:,:,:6]+=.4*torch.cdist(xy,xy)**2
        brute[:,:,6]=10
        best,index=brute.min(2)
        expected=best.topk(3,0,largest=False).values
        win=best.argmin(0)
        self.assertTrue(torch.equal(cells,ids[win]*7+index[win,torch.arange(6)]))
        torch.testing.assert_close(raw,torch.stack((expected[0],expected.mean(0)))*.5)

    def test_abcd(self):
        raw=torch.tensor([[.03,.08],[.02,.09]])
        cell=torch.tensor([0,1])
        st={"mean":torch.tensor([.04,.05]),"sd":torch.tensor([.01,.01]),
            "table":torch.tensor([[.04,.05,.01,.01],[.04,.05,.01,.01]])}
        a=cal.calibrate(raw,cell,st)
        self.assertIs(a["A"],raw)
        torch.testing.assert_close(a["B"],raw)
        torch.testing.assert_close(a["C"],torch.tensor([[0.,.04],[0.,.04]]))
        torch.testing.assert_close(a["D"],(a["A"]+a["C"])*.5)

    def test_pilot_guards(self):
        def row(ap):
            return dict(pixel_ap=ap,pixel_f1=.5,image_ap=.8,image_f1=.7,pixel_aupro=.9)
        scores={c:{"clean_A":row(.6),"clean_B":row(.8 if c==0 else .6),
                   "clean_C":row(.604),"full_A":row(.6),"full_D":row(.598)} for c in range(29)}
        choice=decide(scores,["clean","full"])
        self.assertEqual(choice["clean"]["selected"],"clean_C")
        self.assertEqual(choice["full"]["selected"],"full_A")
