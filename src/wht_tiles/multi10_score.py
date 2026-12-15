"""Score all six maps per development image. No holdout predictions."""
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
import time
import numpy as np
import cv2
from run_multi10 import setup_paths


def diagnostics(fields,masks,components):
    positives = np.concatenate([v[m] for v,m in zip(fields,masks,strict=True)])
    n = int(np.ceil(.7*len(positives)))
    cut = float(np.partition(positives,len(positives)-n)[-n])
    tp = fp = normal = missed = 0
    sizes = np.zeros((3,2),dtype=np.int64)
    for field,mask,info in zip(fields,masks,components,strict=True):
        active = field>=cut
        false = int((active & ~mask).sum())
        fp += false
        if info is None:
            normal += false
            continue
        idx,areas = info
        hits = np.bincount(idx[active],minlength=len(areas)+1)[1:]
        tp += int(hits.sum())
        missed += int(not hits.any())
        for k,select in enumerate((areas<=64,(areas>64)&(areas<=1024),areas>1024)):
            sizes[k] += (hits[select].sum(),areas[select].sum())
    assert tp>=n
    return dict(threshold=cut,tp=tp,fp=fp,normal_fp=normal,missed=missed,sizes=sizes.tolist())


def main():
    target,surface,_ = setup_paths()
    from tile_bank import read,write,digest,SPLIT_HASH,PROJECT
    from stability_study import pixel_metrics,image_metrics,ev,average
    from multi10_distance import METHODS
    cv2.setNumThreads(1)
    split = PROJECT/"项目记录/第二阶段/验证划分.json"
    assert digest(split)==SPLIT_HASH
    dev = {r["image"]:r for r in read(split)["development"]}
    manifest = read(target/"manifest.json")
    paths = manifest["paths"]
    assert len(paths)==len(set(paths))==1760 and set(paths)==set(dev)
    assert manifest["split"]==SPLIT_HASH and manifest["recipe"]==digest(surface/"frozen.json")
    assert manifest["methods"]==list(METHODS)
    for k,v in manifest["code"].items():
        assert digest(target/k)==v
    cfg = dict(manifest=digest(target/"manifest.json"),score=digest(target/"multi10_score.py"))
    by_class = defaultdict(list)
    for i,path in enumerate(paths):
        by_class[dev[path]["category"]].append(i)
    assert len(by_class)==30
    out = target/"metrics"
    out.mkdir(exist_ok=True)
    records = {}

    def evaluate(c,ids):
        old = read(target.parent/"wht_global30_v4"/"development"/(c+".json"))
        rows = [dev[paths[i]] for i in ids]
        assert [r["image"] for r in rows]==old["paths"]
        maps,masks,scores,stats,unique,components = [],[],[],[],[],[]
        for i,route in zip(ids,old["routes"],strict=True):
            path = target/f"{i:04d}.npz"
            start = time.monotonic()
            while not path.exists():
                if time.monotonic()-start>3600:
                    raise TimeoutError(path)
                time.sleep(2)
            with np.load(path,allow_pickle=False) as sample:
                assert int(sample["index"])==i and str(sample["route"])==str(route)
                values,mask = sample["maps"],sample["mask"]
                assert values.shape==(len(METHODS),*mask.shape) and np.isfinite(values).all()
                maps.append(values)
                masks.append(mask)
                scores.append(float(sample["score"]))
                stats.append(sample["stats"])
                unique.append(int(sample["unique"]))
            if mask.any():
                _,idx,cc,_ = cv2.connectedComponentsWithStats(mask.astype("u1"),connectivity=8)
                components.append((idx,cc[1:,cv2.CC_STAT_AREA]))
            else:
                components.append(None)
        err = max(abs(a-b) for a,b in zip(scores,old["scores"],strict=True))
        assert err<1e-6
        whole = image_metrics(rows,scores)
        def measure(j):
            fields = [v[j] for v in maps]
            return dict(**pixel_metrics(fields,masks,ev),**whole),diagnostics(fields,masks,components)
        with ThreadPoolExecutor(3) as pool:
            result = list(pool.map(measure,range(len(METHODS))))
        metrics,points = [dict(zip(METHODS,items,strict=True)) for items in zip(*result)]
        errors = {k:abs(metrics["A"][k]-v) for k,v in old["metrics"]["previous"].items()}
        return dict(config=cfg,count=len(ids),metrics=metrics,points=points,errors=errors,
                    max_score_err=err,stats=np.mean(stats,axis=0).tolist(),
                    dedup=sum(n<12 for n in unique),fallback=sum(n<3 for n in unique))

    for c,ids in by_class.items():
        path = out/(c+".json")
        if not path.exists():
            write(path,evaluate(c,ids))
        r = read(path)
        assert r["config"]==cfg and r["count"]==len(ids)
        records[c] = r
        print(len(records),c,len(ids),[round(v["pixel_ap"]*100,3) for v in r["metrics"].values()],
              "err",max(r["errors"].values()),flush=True)
    summary = dict(config=cfg,macro=average(records,METHODS),per_class=records,fit=read(target/"fit.json"))
    write(target/"summary.json",summary)
    print("COMPLETE",digest(target/"summary.json"),flush=True)


if __name__=="__main__":
    main()
