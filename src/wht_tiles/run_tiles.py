"""Freeze choices on the 536-image development subset before evaluating 448 holdout images."""
from collections import defaultdict, Counter
from pathlib import Path
import argparse
import time
from statistics import mean

import numpy as np
import torch
from PIL import Image
from tile_bank import (BASE, DATA, PROJECT, SPLIT_HASH, MODEL_HASH, setup, write, read, digest)
from tiled_match import TiledMatcher, METHODS


def choose(scores):
    def quality(m):
        return .65*m["pixel_ap"]+.25*m["pixel_f1"]+.10*m["pixel_aupro"]
    best=max(METHODS,key=lambda m:quality(scores[m]))
    if (scores[best]["pixel_ap"] < scores["baseline"]["pixel_ap"]+.01
            or quality(scores[best]) < quality(scores["baseline"])+.005):
        return "baseline"
    return best


def datasets():
    split=PROJECT/"项目记录/第二阶段/验证划分.json"
    assert digest(split)==SPLIT_HASH
    rows=read(split)
    holdout=read(BASE/"holdout448.json")
    assert holdout==[r["image"] for r in rows["holdout"]]
    # This small JSON contains only development paths, never the dense model's metrics.
    dev=read(Path("dev536.json"))
    assert len(set(dev))==len(dev)==536 and set(dev)<={r["image"] for r in rows["development"]}
    assert len(holdout)==len(set(holdout))==448 and set(dev).isdisjoint(holdout)
    groups=[]
    for paths in (dev,holdout):
        bycat=defaultdict(list)
        for p in paths:
            bycat[p.split("/")[0]].append(p)
        groups.append(dict(sorted(bycat.items(),key=lambda item:(len(item[1]),item[0]))))
    assert len(groups[0])==29 and groups[0].keys()==groups[1].keys()
    return groups


def evaluate(model,paths,is_dev):
    import eval_offline as ev
    from evaluate_full import pixel_metrics
    from sklearn.metrics import average_precision_score
    maps=defaultdict(list)
    masks,scores,labels,groups=[],[],[],[]
    for path in paths:
        with Image.open(DATA/path) as image:
            score,out,g=model.predict(image,controls=not is_dev)
            h,w=image.height,image.width
        assert 0<=score<=1
        groups.append(g)
        scores.append(score)
        size=ev.target_size(h,w,512)
        for k,field in out.items():
            assert field.shape==(h,w) and np.isfinite(field).all() and 0<=field.min() and field.max()<=1
            maps[k].append(ev._resize_amap(field,*size) if size!=(h,w) else field.astype(np.float64))
        cat,split,defect,f=Path(path).parts
        assert split=="test"
        labels.append(defect!="good")
        if labels[-1]:
            mask=ev.load_gt_mask(str(DATA/cat/"ground_truth"/defect/f))
            assert mask.shape==(h,w) and mask.any()
            masks.append((ev._resize_mask(mask,*size) if size!=(h,w) else mask).astype(bool))
        else:
            masks.append(np.zeros(size,dtype=bool))
    results={}
    for k,fields in maps.items():
        assert len(fields)==len(paths)
        if not is_dev and k=="selected":
            same=next((name for name in ("baseline","fusion")
                       if all(np.array_equal(a,b) for a,b in zip(fields,maps[name]))),None)
            if same:
                results[k]=dict(results[same])
                continue
        results[k]=pixel_metrics(fields,masks,ev)
        results[k].update(image_ap=float(average_precision_score(labels,scores)),
                          image_f1=float(ev.M.f1_score_max(labels,scores)))
        assert all(np.isfinite(x) for x in results[k].values())
    return dict(paths=paths,scores=scores,retrieved=groups,metrics=results,n=len(paths))


def aggregate(products):
    from evaluate_full import weighted_score
    first=next(iter(products.values()))["metrics"]
    result={}
    for method in first:
        row={key:mean(p["metrics"][method][key] for p in products.values()) for key in first[method]}
        row["weighted"]=weighted_score(row)
        result[method]=row
    return result


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=Path("trial"))
    args=p.parse_args()
    setup()
    dev,holdout=datasets()
    out=args.out
    out.mkdir(exist_ok=True)
    build=read(Path("build.json"))
    assert build["parent"]==MODEL_HASH and build["code"]==digest(Path("tile_bank.py"))
    assert Path("tiles.pt").stat().st_size==build["bytes"]
    config=dict(code={p:digest(Path(p)) for p in ("run_tiles.py","tile_bank.py","tiled_match.py")},
                build=build,dev=digest(Path("dev536.json")),split=SPLIT_HASH)
    print("Loading wCoat and tile references",flush=True)
    model=TiledMatcher()
    print("Loaded",torch.cuda.memory_allocated()/2**20,flush=True)
    summary={}
    for part,groups in (("development",dev),("holdout",holdout)):
        folder=out/part
        folder.mkdir(exist_ok=True)
        is_dev=part=="development"
        if not is_dev:
            frozen=read(out/"selection.json")
            assert frozen["config"]==config
            model.recipe=frozen["recipe"]
        print("Start",part,flush=True)
        products={}
        for i,(c,paths) in enumerate(groups.items(),1):
            start=time.perf_counter()
            f=folder/(c+".json")
            if not f.exists():
                record=evaluate(model,paths,is_dev)
                record.update(config=config,seconds=time.perf_counter()-start,
                              recipe=None if is_dev else digest(out/"selection.json"))
                write(f,record)
            rec=read(f)
            assert rec["config"]==config and rec["paths"]==paths
            assert is_dev or rec["recipe"]==digest(out/"selection.json")
            products[c]=rec
            print(part,i,c,len(paths),*[round(100*v["pixel_ap"],2) for v in rec["metrics"].values()],
                  choose(rec["metrics"]) if is_dev else model.recipe[c],round(rec["seconds"],1),flush=True)
        macro=aggregate(products)
        print(part,"macro", {k:round(v["pixel_ap"]*100,3) for k,v in macro.items()},flush=True)
        if is_dev:
            decision=dict(config=config,recipe={c:choose(r["metrics"]) for c,r in products.items()},macro=macro)
            if (out/"selection.json").exists():
                assert read(out/"selection.json")==decision
            else:
                write(out/"selection.json",decision)
            print("Frozen",Counter(decision["recipe"].values()),flush=True)
        else:
            previous=read(BASE/"holdout/summary.json")
            score_delta=0.
            metric_delta=0.
            for c,rec in products.items():
                orig=read(BASE/"holdout"/(c+".json"))
                assert [x["image"] for x in orig["images"]]==rec["paths"]
                score_delta=max(score_delta,max(abs(a-b["score"]) for a,b in zip(rec["scores"],orig["images"])))
                metric_delta=max(metric_delta,max(abs(v-previous["per_category"][c][k]) for k,v in rec["metrics"]["baseline"].items()))
            summary.update(max_abs_score_delta=score_delta,max_abs_metric_delta=metric_delta,
                           selected_recipe=frozen["recipe"],selection_sha256=digest(out/"selection.json"))
        summary[part]=dict(macro=macro,per_class={c:r["metrics"] for c,r in products.items()},
                           images=sum(r["n"] for r in products.values()),
                           retrieved_same_group=sum(sum(g==c for g in r["retrieved"]) for c,r in products.items()))
    summary.update(config=config,peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20)
    write(out/"summary.json",summary)
    print("Completed",summary["holdout"]["macro"],flush=True)


if __name__=="__main__":
    main()
