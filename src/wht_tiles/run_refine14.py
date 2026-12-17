"""Paired exact scoring on the development split. Never fit against the masks."""
from concurrent.futures import ThreadPoolExecutor
from time import monotonic,sleep
import cv2
import numpy as np
from cache_refine14 import DEV,prepare
from refine14 import grid,adjust,METHODS


def sample(path,score,check):
    with np.load(path) as z:
        heat,rgb,mask = z["heat"],z["rgb"],z["mask"]
    low = grid(heat)
    assert mask.shape==low.shape==rgb.shape[:2]
    fields = {"base":low}
    for name in METHODS[1:]:
        if name=="joint":
            from refine14 import factors
            raw = appearance*factors(low,score)[1]
            if check:
                assert np.array_equal(raw,adjust(heat,low,rgb,score,name))
        else:
            raw = adjust(heat,low,rgb,score,name)
            if name=="appearance":
                appearance = raw
        assert raw.shape==heat.shape and np.isfinite(raw).all() and 0<=raw.min()<=raw.max()<=1
        fields[name] = grid(raw)
    if mask.any():
        dist = cv2.distanceTransform((~mask).astype("u1"),cv2.DIST_L2,5)
        near = (dist>0)&(dist<=5)
    else:
        near = None
    return mask,near,fields


def error_counts(fields,masks,near,recall):
    pos = np.concatenate([v[m] for v,m in zip(fields,masks,strict=True)])
    i = len(pos)-int(np.ceil(len(pos)*recall))
    threshold = float(np.partition(pos,i)[i])
    normal = edge = far = missed = 0
    for f,m,b in zip(fields,masks,near,strict=True):
        active = f>=threshold
        if b is None:
            normal += int(active.sum())
        else:
            n = int((b & active).sum())
            edge += n
            far += int((active & ~m).sum())-n
            missed += int(not (active & m).any())
    return dict(fp=normal+edge+far,normal=normal,edge=edge,far=far,missed=missed)


def main():
    target,_,groups,prev = prepare()
    from tile_bank import read,write,digest
    from stability_study import pixel_metrics,average,ev
    cv2.setNumThreads(1)
    dest = target/"metrics"
    dest.mkdir(exist_ok=True)
    config = dict(dev=DEV,code={n:digest(target/n) for n in
                  ("cache_refine14.py","refine14.py","run_refine14.py")})
    start = monotonic()
    records = {}
    total = 0
    for c in sorted(groups,key=lambda k:(k!="wafer2",-len(groups[k]),k)):
        folder = target/"native"/c
        while not (folder/"done.json").exists():
            if monotonic()-start>5400:
                raise TimeoutError(c)
            sleep(2)
        meta = read(folder/"done.json")
        ref = prev["per_class"][c]
        assert meta["dev"]==DEV and meta["code"]==config["code"]["cache_refine14.py"]
        assert meta["paths"]==ref["paths"] and len(meta["scores"])==len(groups[c])
        assert max(abs(a-b) for a,b in zip(meta["scores"],ref["scores"],strict=True))<1e-6
        path = dest/(c+".json")
        if not path.exists():
            print("start",c,len(groups[c]),flush=True)
            with ThreadPoolExecutor(3) as cpu:
                def one(j):
                    return sample(folder/f"{j}.npz",meta["scores"][j],j==0)
                masks,near,all_maps = zip(*cpu.map(one,range(len(groups[c]))),strict=True)
            base = ref["metrics"]["integrated"]
            whole = {k:base[k] for k in ("image_ap","image_f1")}
            def measure(name):
                fields = [r[name] for r in all_maps]
                return (dict(**pixel_metrics(fields,masks,ev),**whole),
                        {str(q):error_counts(fields,masks,near,q/100) for q in (10,70)})
            with ThreadPoolExecutor(2) as cpu:
                stats = dict(zip(METHODS,cpu.map(measure,METHODS),strict=True))
            del masks,near,all_maps
            metrics = {name:m for name,(m,_) in stats.items()}
            counts = {name:d for name,(_,d) in stats.items()}
            assert max(abs(metrics["base"][k]-v) for k,v in base.items())<1e-8
            old = ref["points"]["integrated"]
            for k in ("fp","missed","normal"):
                assert counts["base"]["70"][k]==old["normal_fp" if k=="normal" else k]
            write(path,dict(config=config,metrics=metrics,counts=counts,n=len(meta["paths"])))
        record = read(path)
        assert record["config"]==config
        records[c] = record
        total += record["n"]
        print("scored",c,total,round(monotonic()-start,1),
              [round(100*record["metrics"][m]["pixel_ap"],3) for m in METHODS],flush=True)
    assert total==1760
    write(target/"summary.json",dict(config=config,macro=average(records,METHODS),per_class=records))
    print("COMPLETE",total,digest(target/"summary.json"),flush=True)


if __name__=="__main__":
    main()
