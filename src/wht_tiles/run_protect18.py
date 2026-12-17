"""Validate adaptive protection on all development inputs and verify joint replay."""
from concurrent.futures import ThreadPoolExecutor
from time import monotonic
from pathlib import Path
import torch
import numpy as np
import cv2
from cache_refine14 import prepare,DEV
from run_refine14 import error_counts
from protect18 import METHODS,risk,maps,grid

PRIOR = "27f310153720c02fe62e7b89fd0ae185e185e25fc525fa368b76c8a16b9b08e9"


@torch.inference_mode()
def sample(path,route,bank,protected):
    with np.load(path) as z:
        raw,rgb,mask = z["heat"],z["rgb"],z["mask"]
    outputs = maps(raw,rgb,route,bank,protected)
    fields,seen = {},{}
    for m,v in outputs.items():
        if id(v) not in seen:
            assert v.shape==raw.shape and 0<=v.min()<=v.max()<=1
            seen[id(v)] = grid(v)
        fields[m] = seen[id(v)]
    assert fields["joint"].shape==mask.shape
    near = None
    if mask.any():
        d = cv2.distanceTransform((~mask).astype("u1"),cv2.DIST_L2,5)
        near = (d>0)&(d<=5)
    return mask,near,fields


def score(path,cfg,ref,results):
    from tile_bank import write
    from stability_study import pixel_metrics,ev
    masks,near,fields = zip(*results,strict=True)
    def measure(m):
        values = [r[m] for r in fields]
        metrics = dict(ref["metrics"]["joint"],**pixel_metrics(values,masks,ev))
        return metrics,{str(q):error_counts(values,masks,near,q/100) for q in (10,70)}
    unique = {}
    keys = {m:tuple(id(f[m]) for f in fields) for m in METHODS}
    for m,k in keys.items():
        unique.setdefault(k,m)
    with ThreadPoolExecutor(2) as pool:
        stats = dict(zip(unique,pool.map(measure,unique.values()),strict=True))
    metrics = {m:stats[k][0] for m,k in keys.items()}
    counts = {m:stats[k][1] for m,k in keys.items()}
    assert max(abs(metrics["joint"][k]-v) for k,v in ref["metrics"]["joint"].items())<1e-8
    assert counts["joint"]==ref["counts"]["joint"]
    write(path,dict(config=cfg,n=len(masks),metrics=metrics,counts=counts))
    print("scored",path.stem,len(masks),[round(metrics[m]["pixel_ap"]*100,3) for m in METHODS],flush=True)


def main():
    target,_,groups,prev = prepare()
    from tile_bank import read,digest,write
    from stability_study import average
    cv2.setNumThreads(1)
    torch.cuda.set_per_process_memory_fraction(.10,0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(1)
    density = target.parent/"wht_density16_v1"
    cache = target.parent/"wht_refine14_v1"
    assert digest(density/"combined.json")==PRIOR
    orig = read(density/"combined.json")
    cfg = orig["config"]
    assert cfg["cache"]==digest(cache/"final.json") and cfg["model"]==digest(density/"density.pt")
    for name,h in cfg["code"].items():
        assert digest(target/name)==h,name
    bank = torch.load(density/"density.pt",map_location="cuda",weights_only=True)
    protected = {c:risk(r) for c,r in orig["per_class"].items() if risk(r)}
    cfg = dict(prior=PRIOR,model=cfg["model"],methods=list(METHODS),protected=protected,
               code={name:digest(target/name) for name in ("protect18.py","diagnose18.py","run_protect18.py")})
    write(target/"policy.json",cfg)
    print("Policy",protected,METHODS,flush=True)
    dest = target/"metrics"
    dest.mkdir(exist_ok=True)
    pending = None
    t = monotonic()
    total = 0
    focus = ("remote_control","infusion_bottle_bottom5","iron_lattice")
    with ThreadPoolExecutor(1) as scorer,ThreadPoolExecutor(3) as workers:
        for c in sorted(groups,key=lambda c:(c not in focus,-len(groups[c]),c)):
            folder = cache/"native"/c
            ref = prev["per_class"][c]
            meta = read(folder/"done.json")
            assert meta["dev"]==DEV and meta["code"]==orig["config"]["code"]["cache_refine14.py"]
            assert meta["paths"]==ref["paths"] and len(ref["routes"])==len(groups[c])
            path = dest/(c+".json")
            if not path.exists():
                print("start",c,len(groups[c]),total,round(monotonic()-t,1),flush=True)
                def one(i):
                    return sample(folder/f"{i}.npz",ref["routes"][i],bank,protected)
                results = list(workers.map(one,range(len(groups[c]))))
                if pending is not None:
                    pending.result()
                pending = scorer.submit(score,path,cfg,orig["per_class"][c],results)
                del results
            total += len(groups[c])
        if pending is not None:
            pending.result()
    records = {c:read(dest/(c+".json")) for c in groups}
    assert total==1760
    for c,r in records.items():
        assert r["config"]==cfg and r["n"]==len(groups[c])
    write(target/"summary.json",dict(config=cfg,per_class=records,macro=average(records,METHODS)))
    print("COMPLETE",total,round(monotonic()-t,1),digest(target/"summary.json"),flush=True)


if __name__=="__main__":
    main()
