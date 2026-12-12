"""Reference assignment, per-image weighting, fallback and deployment lookup."""
from io import BytesIO
from pathlib import Path
import sys
from unittest import TestCase
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src/wht_tiles"))
from calibration import calibrate,observe,finalize
from prototype import spherical,partition,finalize_shared,unpack,leave_out,diagnose


class Prototype(TestCase):
    def test_remove_all_votes_of_one_image(self):
        x=np.array([0,1,1])
        y=np.array([[.2,.1,.7],[.3,.4,.8]])
        z=np.array([[.1,.4,.2],[.4,.5,.4]])
        store=np.zeros((2,5))
        pooled=np.zeros((1,5))
        ids=np.zeros(2,np.int16)
        for values in (y,z):
            observe(store,x,values)
            observe(pooled,ids[x],values)
        rest,own=leave_out(store,x,y)
        np.testing.assert_allclose(rest[:,1],[.1,.3,.3])
        np.testing.assert_allclose(own[:3],[2,.6,.9])
        shared,_=leave_out(pooled,ids[x],y)
        np.testing.assert_allclose(shared[:,1],z[0].mean())
        error=diagnose(store,pooled,ids,["c"],[("c",x,y)])["c"]
        expected=np.abs(y.T-((z.mean(1)+8*np.array([.2,.425]))/9)).mean(0)
        np.testing.assert_allclose(error["shared"],expected)

    def test_cosine_and_repeatability(self):
        x=torch.tensor([[1.,0.],[0.,1.]])
        y=spherical(x,2,7)
        self.assertNotEqual(y[0],y[1])
        self.assertTrue(torch.equal(y,spherical(x*torch.tensor([[4.],[.1]]),2,7)))
        with self.assertRaises(ValueError):
            spherical(x,3,7)

    def test_disjoint_groups_and_padding(self):
        bank=torch.randn(4,5,10)
        bank[:,:,-1]=0
        bank[:,4,-1]=-100
        groups=["b","a","b","a"]
        ids=partition(bank,groups,3,5).reshape(4,5)
        self.assertTrue((ids[:,4]==-1).all())
        self.assertTrue((ids[::2,:4]>=3).all())
        self.assertTrue(((ids[1::2,:4]>=0)&(ids[1::2,:4]<3)).all())
        bank[:,:,:-4]*=2
        bank[:,:,-4:-1]=10000
        bank[:,4,:-4]=999
        np.testing.assert_array_equal(ids.ravel(),partition(bank,groups,3,5))

    def test_collapse_and_serialization(self):
        store=np.zeros((4,5))
        pooled=np.zeros((2,5))
        ids=np.array([0,0,1,-1],np.int16)
        for x in [.1,.3]:
            cells=np.array([0,1,0])
            values=np.array([[x,x+.1,x+.2],[x,x+.2,x+.4]])
            observe(store,cells,values)
            observe(pooled,ids[cells],values)
        np.testing.assert_allclose(pooled[0,:3],[2,.6,.8])
        s,meta=finalize_shared(store,pooled,ids,["a"],2)
        self.assertEqual(meta["shared"]["count"],3)
        self.assertEqual(meta["prototypes"]["observed"],1)
        buf=BytesIO()
        torch.save({"scale":s},buf)
        buf.seek(0)
        stats=unpack(torch.load(buf,weights_only=True))["scale"]
        raw=torch.tensor([[.1,.1,.1],[.2,.2,.2]])
        out=calibrate(raw,torch.arange(3),stats)
        self.assertTrue(torch.equal(out["A"],raw))
        for v in out.values():
            self.assertTrue(torch.equal(v[:,0],v[:,1]))
            self.assertTrue(torch.isfinite(v).all())

    def test_one_to_one_replays_previous_posterior(self):
        old=np.zeros((4,5))
        observe(old,np.arange(4),np.array([[.1,.2,.3,.4],[.2,.4,.6,.8]]))
        groups=["b","a"]
        prev,_=finalize(old,groups,2,np.ones(4,bool))
        ids=np.array([2,3,0,1],np.int16)
        state,_=finalize_shared(old,old[ids],ids,groups,2)
        shared=unpack({"x":state})["x"]
        for key in ("mean","sd"):
            self.assertTrue(torch.equal(prev[key],shared[key]))
        self.assertTrue(torch.equal(prev["table"],shared["table"][torch.arange(4)]))
