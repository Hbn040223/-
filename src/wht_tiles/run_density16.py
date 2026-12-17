"""Score fixed normal-density segmenters using the original native development heatmaps."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic
import cv2
import numpy as np
import torch
from cache_refine14 import prepare,DEV
from run_refine14 import error_counts
from refine14 import grid
from density16 import METHODS,apply,combine,evidence

PREVIOUS = "b4820146f326e549f54ed9a1f3e4f9fa6c50318233424c01859b71475658d878"


@torch.inference_mode()
def sample(path,route,bank,check):
    with np.load(path) as z:
        heat,rgb,mask = z["heat"],z["rgb"],z["mask"]
    assert route in bank
    fields = {"base":grid(heat)}
    assert mask.shape==fields["base"].shape==rgb.shape[:2]
    signals = evidence(rgb,bank[route])
    for m in METHODS[1:]:
        out = combine(heat,signals,m)
        assert out.shape==heat.shape and 0<=out.min()<=out.max()<=1
        if check:
            assert np.allclose(out,apply(heat,rgb,route,bank,m),atol=1e-7,rtol=1e-6)
        fields[m] = grid(out)
    near = None
    if mask.any():
        d = cv2.distanceTransform((~mask).astype("u1"),cv2.DIST_L2,5)
        near = (d>0)&(d<=5)
    return mask,near,fields


def score(path,config,ref,results):
    from tile_bank import write
    from stability_study import pixel_metrics,ev
    masks,near,maps = zip(*results,strict=True)
    base = ref["metrics"]["integrated"]
    def measure(m):
        fields = [r[m] for r in maps]
        metrics = dict(base,**pixel_metrics(fields,masks,ev))
        return metrics,{str(q):error_counts(fields,masks,near,q/100) for q in (10,70)}
    with ThreadPoolExecutor(2) as pool:
        values = dict(zip(METHODS,pool.map(measure,METHODS),strict=True))
    metrics = {k:v[0] for k,v in values.items()}
    counts = {k:v[1] for k,v in values.items()}
    assert max(abs(metrics["base"][k]-base[k]) for k in base)<1e-8
    for k in ("fp","normal","missed"):
        assert ref["points"]["integrated"]["normal_fp" if k=="normal" else k]==counts["base"]["70"][k]
    write(path,dict(config=config,n=len(masks),metrics=metrics,counts=counts))
    print("scored",path.stem,len(masks),[round(metrics[k]["pixel_ap"]*100,3) for k in METHODS],flush=True)


def main():
    target,_,groups,prev = prepare()
    from tile_bank import read,digest,write
    from stability_study import average
    cv2.setNumThreads(1)
    torch.cuda.set_per_process_memory_fraction(.10,0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(1)
    prior = target.parent/"wht_refine14_v1"
    assert digest(prior/"final.json")==PREVIOUS
    code = read(prior/"final.json")["config"]["code"]
    fit = read(target/"fit.json")
    files = {k:code[k] for k in ("refine14.py","cache_refine14.py","run_refine14.py")}
    files.update(fit["code"])
    files[Path(__file__).name] = digest(Path(__file__))
    for name,h in files.items():
        assert digest(target/name)==h,name
    assert fit["model"]==digest(target/"density.pt")
    cfg = dict(dev=DEV,code=files,cache=PREVIOUS,fit=digest(target/"fit.json"),model=fit["model"])
    bank = torch.load(target/"density.pt",map_location="cuda",weights_only=True)
    assert set(bank)==set(groups)
    dest = target/"metrics"
    dest.mkdir(exist_ok=True)
    t = monotonic()
    pending = None
    total = 0
    print(torch.cuda.get_device_name(),METHODS,flush=True)
    with ThreadPoolExecutor(1) as scorer,ThreadPoolExecutor(3) as workers:
        for c in sorted(groups,key=lambda c:(-len(groups[c]),c)):
            folder = prior/"native"/c
            ref = prev["per_class"][c]
            meta = read(folder/"done.json")
            assert meta["code"]==files["cache_refine14.py"] and meta["dev"]==DEV
            assert meta["paths"]==ref["paths"] and len(ref["routes"])==len(groups[c])
            assert max(abs(x-y) for x,y in zip(meta["scores"],ref["scores"],strict=True))<1e-6
            path = dest/(c+".json")
            if not path.exists():
                print("start",c,len(groups[c]),total,round(monotonic()-t,1),flush=True)
                def one(i):
                    return sample(folder/f"{i}.npz",ref["routes"][i],bank,i==0)
                results = list(workers.map(one,range(len(groups[c]))))
                if pending is not None:
                    pending.result()
                pending = scorer.submit(score,path,cfg,ref,results)
                del results
            total += len(groups[c])
        if pending is not None:
            pending.result()
    records = {c:read(dest/(c+".json")) for c in groups}
    assert total==1760
    for c,r in records.items():
        assert r["config"]==cfg and r["n"]==len(groups[c])
    write(target/"summary.json",dict(config=cfg,macro=average(records,METHODS),per_class=records,
                                     peak_mib=torch.cuda.max_memory_allocated()/2**20))
    print("COMPLETE",total,round(monotonic()-t,1),digest(target/"summary.json"),flush=True)


if __name__=="__main__":
    main()
