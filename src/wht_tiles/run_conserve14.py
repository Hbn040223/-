"""One final development check of two ways to limit perturbation of the heatmap."""
from concurrent.futures import ThreadPoolExecutor
from time import monotonic
import cv2
import numpy as np
from cache_refine14 import prepare,DEV
from run_refine14 import error_counts
from conserve14 import grid,appearance_vote,correct,OPTIONS


def evaluate_sample(path):
    with np.load(path) as z:
        raw,mask,rgb = z["heat"],z["mask"],z["rgb"]
    low = grid(raw)
    vote = appearance_vote(low,rgb)
    fields = {}
    for name in OPTIONS:
        field = correct(raw,low,vote,name)
        assert field.shape==raw.shape and 0<=field.min()<=field.max()<=1
        fields[name] = grid(field)
    near = None
    if mask.any():
        d = cv2.distanceTransform((~mask).astype("u1"),cv2.DIST_L2,5)
        near = (d>0)&(d<=5)
    return mask,near,fields


def main():
    target,_,groups,prev = prepare()
    from tile_bank import read,write,digest
    from stability_study import pixel_metrics,average,ev
    cv2.setNumThreads(1)
    start = monotonic()
    first = read(target/"combined.json")
    config = first["config"]
    assert config["dev"]==DEV
    for name,h in config["code"].items():
        assert digest(target/name)==h
    config["code"].update({n:digest(target/n) for n in ("conserve14.py","run_conserve14.py")})
    config["combined_sha256"] = digest(target/"combined.json")
    records = first["per_class"]
    total = 0
    with ThreadPoolExecutor(3) as cpu:
        for c,rows in groups.items():
            folder = target/"native"/c
            meta = read(folder/"done.json")
            assert meta["dev"]==DEV and meta["paths"]==prev["per_class"][c]["paths"]
            assert meta["code"]==config["code"]["cache_refine14.py"]
            ref = records[c]
            assert len(rows)==ref["n"]
            masks,near,maps = zip(*cpu.map(evaluate_sample,[folder/f"{i}.npz" for i in range(len(rows))]),strict=True)
            def measure(name):
                fields = [r[name] for r in maps]
                metric = dict(ref["metrics"]["base"],**pixel_metrics(fields,masks,ev))
                return metric,{str(q):error_counts(fields,masks,near,q/100) for q in (10,70)}
            for name,(metric,counts) in zip(OPTIONS,cpu.map(measure,OPTIONS),strict=True):
                ref["metrics"][name] = metric
                ref["counts"][name] = counts
            del masks,near,maps
            ref["config"] = config
            total += len(rows)
            print("scored",c,total,round(monotonic()-start,1),
                  [round(ref["metrics"][m]["pixel_ap"]*100,3) for m in ("base",*OPTIONS)],flush=True)
    assert len(records)==30 and total==1760
    methods = list(records[c]["metrics"])
    write(target/"final.json",dict(config=config,macro=average(records,methods),per_class=records))
    print("COMPLETE",total,digest(target/"final.json"),flush=True)


if __name__=="__main__":
    main()
