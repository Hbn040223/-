from pathlib import Path
import sys
import unittest
import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src/wht_tiles"))
import robust_choice as rc
from stable_maps import evidence, OPTIONS
from repeat_gate import choose


class StableTests(unittest.TestCase):
    def test_gate(self):
        def source(a,b):
            return choose(dict(matches=dict(stable=a,core=b),replicates=[None]*5))
        self.assertEqual(source(3,5),"stable")
        self.assertEqual(source(2,3),"core")
        self.assertEqual(source(2,2),"wcoat")

    def test_development_subset(self):
        rows=[dict(image=str(i),label=int(i%3!=2),defect=str(i%3)) for i in range(83)]
        first={str(i) for i in range(20)}
        keep=rc.expand(rows,first)
        paths={r["image"] for r in keep}
        self.assertEqual(len(paths),44)
        self.assertTrue(first <= paths)
        self.assertEqual(paths,{r["image"] for r in rc.expand(rows[::-1],first)})
        folds=rc.subsets(keep,first)
        self.assertEqual(sorted(folds["previous"]+folds["extra"]),folds["all"])
        self.assertEqual(sorted(i for j in range(5) for i in set(folds["all"])-set(folds["omit"+str(j)])),folds["all"])
        self.assertTrue(all(not keep[i]["label"] or keep[i]["defect"]!="1" for i in folds["without_1"]))

    def test_resampled_histograms_ties(self):
        a=np.array([[0,.1,.1,1],[0,.5,.2,.2]],np.float32)
        y=np.array([[1,1,0,0],[0,1,0,1]],bool)
        sets={"both":[0,1],"first":[0]}
        stats=rc.metrics([rc.histogram(x,m) for x,m in zip(a,y)],sets)
        for k,idx in sets.items():
            m,x=y[idx].ravel(),a[idx].ravel()
            self.assertAlmostEqual(stats[k]["ap"],average_precision_score(m,x))
            p,r,_=precision_recall_curve(m,x)
            self.assertAlmostEqual(stats[k]["f1"],max(2*p*r/np.maximum(1e-9,p+r)))

    def test_reject_fragile_winners(self):
        def metric(ap):
            return {k:dict(ap=ap,f1=.5) for k in ["all","extra"]+["omit"+str(i) for i in range(5)]}
        s={k:metric(.50) for k in OPTIONS}
        s.update(tiles=metric(.9),fusion=metric(.75),detail=metric(.65),gentle=metric(.52),texture=metric(.53))
        s["fusion"]["extra"]["ap"]=.46
        for i in range(2):
            s["detail"]["omit"+str(i)]["ap"]=.49
        for n in (1,2):
            self.assertEqual(rc.select(s,n,OPTIONS)["stable"],"baseline")
        d=rc.select(s,17,OPTIONS)
        self.assertEqual((d["core"],d["stable"]),("gentle","texture"))
        for k in ("tiles","fusion","detail"):
            self.assertFalse(d["audit"][k]["admissible"])
        self.assertEqual(rc.select(s,4,OPTIONS)["core"],"baseline")

    def test_local_evidence(self):
        x=np.full((60,80,3),125,np.uint8)
        normal=x.copy()
        x[20:30,20:30]=0
        x[35:45,35:45]=255
        ev=evidence(x,[normal]*6)
        self.assertGreater(ev["shade"][25,25],ev["spark"][25,25])
        self.assertGreater(ev["spark"][40,40],ev["shade"][40,40])
        for heat in ev.values():
            self.assertTrue((heat>=0).all() and (heat<=1).all())

    def test_small_sample_refit(self):
        for n in (7,21):
            rows=[dict(image=str(i),label=int(i%2==0),defect="line") for i in range(n)]
            truth=np.array([True,False])
            bins={k:[rc.histogram(np.array([.8,.2] if k=="fusion" else [.2,.8]),
                                  truth if r["label"] else truth & False) for r in rows] for k in OPTIONS}
            perf={k:rc.metrics(v,rc.subsets(rows,set())) for k,v in bins.items()}
            d=rc.repeat_selection(rows,set(),bins,perf,OPTIONS)
            self.assertEqual(d["full"]["stable"],"fusion")
            self.assertEqual(d["matches"]["stable"],n if n==7 else 5)


if __name__=="__main__":
    unittest.main()
