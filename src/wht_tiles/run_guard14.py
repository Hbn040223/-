"""Evaluate the guarded corrections from the same native outputs and masks."""
from concurrent.futures import ThreadPoolExecutor
from time import monotonic,sleep
import cv2
import numpy as np
from cache_refine14 import prepare,DEV
from run_refine14 import error_counts
from guard14 import grid,appearance_vote,guarded,GUARDS


def score_one(p):
    with np.load(p) as z:
        raw,mask,rgb = z["heat"],z["mask"],z["rgb"]
    low = grid(raw)
    vote = appearance_vote(low,rgb)
    maps = {}
    for name in GUARDS:
        field = guarded(raw,low,vote,name)
        assert field.shape==raw.shape and 0<=field.min()<=field.max()<=1
        maps[name] = grid(field)
    near = None
    if mask.any():
        d = cv2.distanceTransform((~mask).astype("u1"),cv2.DIST_L2,5)
        near = (d>0)&(d<=5)
    return mask,near,maps


def main():
    target,_,groups,prev = prepare()
    from tile_bank import read,write,digest
    from stability_study import pixel_metrics,average,ev
    cv2.setNumThreads(1)
    start = monotonic()
    while not (target/"summary.json").exists():
        if monotonic()-start>900:
            raise TimeoutError("first five variants")
        sleep(2)
    first = read(target/"summary.json")
    config = first["config"]
    assert config["dev"]==DEV
    for name,h in config["code"].items():
        assert digest(target/name)==h
    config["code"].update({n:digest(target/n) for n in ("guard14.py","run_guard14.py")})
    config["first_sha256"] = digest(target/"summary.json")
    records = {}
    total = 0
    dest = target/"extra"
    dest.mkdir(exist_ok=True)
    with ThreadPoolExecutor(3) as cpu:
        for c,rows in groups.items():
            folder = target/"native"/c
            meta = read(folder/"done.json")
            assert meta["dev"]==DEV and meta["paths"]==prev["per_class"][c]["paths"]
            assert meta["code"]==config["code"]["cache_refine14.py"]
            ref = first["per_class"][c]
            assert len(rows)==ref["n"]
            path = dest/(c+".json")
            if not path.exists():
                masks,near,maps = zip(*cpu.map(score_one,[folder/f"{i}.npz" for i in range(len(rows))]),strict=True)
                def measure(name):
                    fields = [r[name] for r in maps]
                    metric = dict(ref["metrics"]["base"],**pixel_metrics(fields,masks,ev))
                    return metric,{str(q):error_counts(fields,masks,near,q/100) for q in (10,70)}
                for name,(metric,counts) in zip(GUARDS,cpu.map(measure,GUARDS),strict=True):
                    ref["metrics"][name] = metric
                    ref["counts"][name] = counts
                del masks,near,maps
                ref["config"] = config
                write(path,ref)
            records[c] = read(path)
            assert records[c]["config"]==config
            total += len(rows)
            print("scored",c,total,round(monotonic()-start,1),
                  [round(v["pixel_ap"]*100,3) for v in records[c]["metrics"].values()],flush=True)
    assert len(records)==30 and total==1760
    methods = list(records[c]["metrics"])
    write(target/"combined.json",dict(config=config,macro=average(records,methods),per_class=records))
    print("COMPLETE",total,digest(target/"combined.json"),flush=True)


if __name__=="__main__":
    main()
