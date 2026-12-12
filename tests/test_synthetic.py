"""Unit tests for normal-only feature perturbation, training and frozen inference."""
from pathlib import Path
import sys
from unittest import TestCase
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src/wht_tiles"))
import synthetic as s


class Synthetic(TestCase):
    def test_self_and_duplicate_exclusion(self):
        sim=np.eye(5)
        groups=["a","a","a","b","b"]
        ids=s.training_neighbors(groups,sim,[1,1,2,3,4])
        self.assertEqual(ids,[[2],[2],[0],[4],[3]])
        self.assertEqual(s.unique_indices(groups,[1,1,2,3,4]),[0,2,3,4])
        self.assertEqual(s.unique_indices(["a","b"],[1,1]),[0,1])
        with self.assertRaises(ValueError):
            s.training_neighbors(groups,sim,[1,1,1,3,4])

    def test_repeatable_masks_and_immutable_normal_bank(self):
        images=[np.full((81,115),i,np.float32) for i in range(7)]
        old=np.array(images)
        output=[s.make_crop(images,0,[list(range(1,7))],np.random.default_rng(2)) for _ in range(2)]
        for a,b in zip(*output):
            np.testing.assert_array_equal(a,b)
        x,y=output[0]
        self.assertEqual(x.shape,(12,112,112))
        self.assertEqual(y.shape,(1,112,112))
        self.assertTrue(np.isfinite(x).all())
        self.assertTrue(set(np.unique(y))<={0.,1.})
        np.testing.assert_array_equal(images,old)
        stack=np.stack(images)
        np.testing.assert_array_equal(s.features(stack),s.features(stack,np.zeros_like(stack[0])))

    def test_gradient_and_eval_state(self):
        torch.manual_seed(s.SEED)
        head=s.LocalHead()
        opt=torch.optim.AdamW(head.parameters(),lr=.001)
        rng=np.random.default_rng(123)
        x,y=zip(*(s.make_crop([np.full((115,120),i,np.float32) for i in range(4)],0,[[1,2,3]],rng)
                  for _ in range(3)))
        batch=torch.from_numpy(np.stack(x))
        mask=torch.from_numpy(np.stack(y))
        self.assertGreater(mask.sum().item(),0)
        old=head.out.weight.detach().clone()
        loss=s.objective(head(batch),mask)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        opt.step()
        self.assertFalse(torch.equal(old,head.out.weight))
        head.eval().requires_grad_(False)
        before={k:v.clone() for k,v in head.state_dict().items()}
        im=np.full((73,127,3),222,np.uint8)
        prob=s.local_probability(head,im,[im[:63],im,im])
        self.assertEqual(prob.shape,(73,127))
        self.assertTrue(0<=prob.min()<=prob.max()<=1)
        self.assertTrue(all(torch.equal(before[k],v) for k,v in head.state_dict().items()))

    def test_no_change_to_baseline(self):
        x=np.linspace(0.,1.,64,dtype="f").reshape(8,8)
        p=x[::-1]
        self.assertIs(s.fuse(x,p,"A"),x)
        self.assertTrue((s.fuse(x,p,"C")<=s.fuse(x,p,"B")+1e-6).all())
        self.assertTrue((s.fuse(x,p,"B")<=x).all())
        np.testing.assert_array_equal(s.fuse(x,np.ones_like(p),"C"),x)
