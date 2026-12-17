"""Four ablations on the identical 1,760 native inputs, using the locked density bank."""
from concurrent.futures import ThreadPoolExecutor
from time import monotonic
import cv2
import numpy as np
import torch
from cache_refine14 import prepare,DEV
from run_refine14 import error_counts
from agreement16 import EXTRA,grid,appearance_vote,combine_extra,evidence
from density16 import METHODS

FIRST = "922f97a486e8eb048d0e7198e6bbd5600def961c808e0ed6d32586dd9684c425"


@torch.inference_mode()
def sample(path,route,bank):
    with np.load(path) as z:
        heat,rgb,mask = z["heat"],z["rgb"],z["mask"]
    low = grid(heat)
    assert mask.shape==low.shape==rgb.shape[:2] and route in bank
    signals = evidence(rgb,bank[route])
    vote = appearance_vote(low,rgb)
    fields = {}
    for m in EXTRA:
        out = combine_extra(heat,signals,low,vote,m)
        assert out.shape==heat.shape and 0<=out.min()<=out.max()<=1
        fields[m] = grid(out)
    near = None
    if mask.any():
        d = cv2.distanceTransform((~mask).astype("u1"),cv2.DIST_L2,5)
        near = (d>0)&(d<=5)
    return mask,near,fields


def score(path,cfg,r,results):
    from tile_bank import write
    from stability_study import pixel_metrics,ev
    masks,near,maps = zip(*results,strict=True)
    def measure(m):
        fields = [v[m] for v in maps]
        metrics = dict(r["metrics"]["base"],**pixel_metrics(fields,masks,ev))
        return metrics,{str(q):error_counts(fields,masks,near,q/100) for q in (10,70)}
    with ThreadPoolExecutor(2) as pool:
        for m,(metric,counts) in zip(EXTRA,pool.map(measure,EXTRA),strict=True):
            r["metrics"][m] = metric
            r["counts"][m] = counts
    r["config"] = cfg
    write(path,r)
    print("scored",path.stem,len(masks),[round(r["metrics"][k]["pixel_ap"]*100,3)
          for k in ("base",*EXTRA)],flush=True)


def main():
    target,_,groups,prev = prepare()
    from tile_bank import read,digest,write
    from stability_study import average
    cv2.setNumThreads(1)
    torch.cuda.set_per_process_memory_fraction(.10,0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(1)
    prior = target.parent/"wht_refine14_v1"
    assert digest(target/"summary.json")==FIRST
    original = read(target/"summary.json")
    cfg = original["config"]
    cfg["first"] = FIRST
    assert digest(prior/"final.json")==cfg["cache"]
    old = read(prior/"final.json")["config"]["code"]
    for k in ("conserve14.py","guard14.py"):
        cfg["code"][k] = old[k]
    for k in ("agreement16.py","run_agreement16.py"):
        cfg["code"][k] = digest(target/k)
    for name,h in cfg["code"].items():
        assert digest(target/name)==h,name
    assert digest(target/"density.pt")==cfg["model"]
    bank = torch.load(target/"density.pt",map_location="cuda",weights_only=True)
    dest = target/"extra"
    dest.mkdir(exist_ok=True)
    t = monotonic()
    pending = None
    total = 0
    print(torch.cuda.get_device_name(),EXTRA,flush=True)
    with ThreadPoolExecutor(1) as scorer,ThreadPoolExecutor(3) as workers:
        for c in sorted(groups,key=lambda c:(-len(groups[c]),c)):
            folder = prior/"native"/c
            ref = prev["per_class"][c]
            meta = read(folder/"done.json")
            assert meta["code"]==cfg["code"]["cache_refine14.py"] and meta["dev"]==DEV
            assert meta["paths"]==ref["paths"] and len(ref["routes"])==len(groups[c])
            path = dest/(c+".json")
            if not path.exists():
                print("start",c,len(groups[c]),total,round(monotonic()-t,1),flush=True)
                def one(i):
                    return sample(folder/f"{i}.npz",ref["routes"][i],bank)
                results = list(workers.map(one,range(len(groups[c]))))
                if pending is not None:
                    pending.result()
                pending = scorer.submit(score,path,cfg,original["per_class"][c],results)
                del results
            total += len(groups[c])
        if pending is not None:
            pending.result()
    records = {c:read(dest/(c+".json")) for c in groups}
    assert total==1760
    for c,r in records.items():
        assert r["config"]==cfg and r["n"]==len(groups[c])
    write(target/"combined.json",dict(config=cfg,macro=average(records,(*METHODS,*EXTRA)),per_class=records,
                                     peak_mib=torch.cuda.max_memory_allocated()/2**20))
    print("COMPLETE",total,round(monotonic()-t,1),digest(target/"combined.json"),flush=True)


if __name__=="__main__":
    main()
