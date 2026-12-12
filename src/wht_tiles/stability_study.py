"""Replay the frozen 55.28% pipeline, select on 998 development images, then compare once."""
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
import cv2
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import average_precision_score

from tile_bank import DATA,PROJECT,SPLIT_HASH,read,digest,write
import eval_offline as ev
from evaluate_full import pixel_metrics,weighted_score
from stable_maps import raw_predictions,generate,OPTIONS,TRIALS
from robust_choice import expand,subsets,select,metrics,histogram,repeat_selection


def load_one(row):
    with Image.open(DATA/row["image"]) as im:
        rgb=im.convert("RGB")
    return rgb


def fetch(rows):
    with ThreadPoolExecutor(2) as pool:
        for i in range(0,len(rows),4):
            yield from pool.map(load_one,rows[i:i+4])


def truth(row,size):
    w,h=size
    dims=ev.target_size(h,w,512)
    if not row["label"]:
        return np.zeros(dims,dtype=bool)
    mask=ev.load_gt_mask(str(DATA/row["mask"]))
    assert mask.shape==(h,w)
    return (ev._resize_mask(mask,*dims) if dims!=(h,w) else mask).astype(bool)


def image_metrics(rows,scores):
    y=[r["label"] for r in rows]
    return dict(image_ap=float(average_precision_score(y,scores)),image_f1=float(ev.M.f1_score_max(y,scores)))


def develop(model,rows,first):
    folds=subsets(rows,first)
    bins=defaultdict(list)
    scores,groups=[],[]
    for row,im in zip(rows,fetch(rows)):
        parts=raw_predictions(model,im)
        scores.append(parts[0])
        groups.append(parts[1])
        mask=truth(row,im.size)
        for key,heat in generate(model,parts,set(TRIALS)):
            assert heat.shape==im.size[::-1]
            # Development only. Exact native-size score maps go to the official resizer on holdout.
            low=cv2.resize(heat,mask.shape[::-1],interpolation=cv2.INTER_LINEAR)
            bins[key].append(histogram(low,mask))
    assert set(bins)==set(TRIALS) and len(scores)==len(rows)
    perf={k:metrics(bins[k],folds) for k in TRIALS}
    decision=select(perf,sum(r["label"] for r in rows),OPTIONS)
    repeat=repeat_selection(rows,first,bins,perf,OPTIONS)
    return dict(metrics=perf,subsets=folds,decision=decision,groups=groups,scores=scores,repeat=repeat)


def test(model,rows,policies):
    names=list(policies)
    maps=defaultdict(list)
    masks,scores,groups,choices=[],[],[],[]
    for row,im in zip(rows,fetch(rows)):
        parts=raw_predictions(model,im)
        scores.append(parts[0])
        g=parts[1]
        groups.append(g)
        actions={k:recipe.get(g,"baseline") for k,recipe in policies.items()}
        choices.append(actions)
        mask=truth(row,im.size)
        masks.append(mask)
        small={}
        for k,heat in generate(model,parts,set(actions.values())):
            assert heat.shape==im.size[::-1] and np.isfinite(heat).all() and 0<=heat.min() and heat.max()<=1
            small[k]=ev._resize_amap(heat,*mask.shape) if heat.shape!=mask.shape else heat.astype(np.float64)
        for k in names:
            maps[k].append(small[actions[k]])
    assert len(scores)==len(rows)
    whole=image_metrics(rows,scores)
    perf,cache={},{}
    for k in names:
        action=tuple(a[k] for a in choices)
        if action not in cache:
            cache[action]=dict(**pixel_metrics(maps[k],masks,ev),**whole)
        perf[k]=cache[action]
        assert all(np.isfinite(v) for v in perf[k].values())
    return dict(metrics=perf,groups=groups,scores=scores,choices=choices)


def average(held,policies):
    result={}
    for k in policies:
        values=[r["metrics"][k] for r in held.values()]
        row={m:float(np.mean([v[m] for v in values])) for m in values[0]}
        row["weighted"]=weighted_score(row)
        result[k]=row
    return result


def split_rows():
    path=PROJECT/"项目记录/第二阶段/验证划分.json"
    assert digest(path)==SPLIT_HASH
    split=read(path)
    first=set(read(Path("dev536.json")))
    assert len(first)==536
    dev,held=defaultdict(list),defaultdict(list)
    for r in split["holdout"]:
        held[r["category"]].append(r)
    for r in split["development"]:
        if r["category"] in held:
            dev[r["category"]].append(r)
    dev={k:expand(v,first) for k,v in dev.items()}
    dev_paths={r["image"] for v in dev.values() for r in v}
    test_paths={r["image"] for v in held.values() for r in v}
    assert first<=dev_paths and len(dev_paths)==998 and len(test_paths)==448
    assert dev_paths.isdisjoint(test_paths) and len(dev)==len(held)==29
    return first,dev,held


@torch.inference_mode()
def run(target,model):
    first,dev,held=split_rows()
    previous=read(Path("trial/selection.json"))["recipe"]
    code={k:digest(target/k) for k in ("run_stable.py","stability_study.py","stable_maps.py","robust_choice.py")}
    config=dict(code=code,split=SPLIT_HASH,previous=digest(Path("trial/selection.json")))
    def phase(name,data,policies=None):
        is_dev=name=="development"
        folder=target/name
        folder.mkdir(exist_ok=True)
        expected=None if is_dev else digest(target/"frozen.json")
        records={}
        for n,k in enumerate(sorted(data,key=lambda c:(c!="silicon_piece1",len(data[c]),c)),1):
            dest=folder/(k+".json")
            rows=data[k]
            paths=[r["image"] for r in rows]
            if not dest.is_file():
                print("start",name,n,k,len(rows),flush=True)
                t=time.perf_counter()
                row=develop(model,rows,first) if is_dev else test(model,rows,policies)
                row.update(config=config,selection=expected,paths=paths,seconds=time.perf_counter()-t)
                write(dest,row)
            r=read(dest)
            assert r["config"]==config and r["selection"]==expected and paths==r["paths"]
            records[k]=r
            if is_dev:
                keys=(previous[k],r["decision"]["core"],r["decision"]["stable"])
                info=[(m,round(r["metrics"][m]["all"]["ap"]*100,2)) for m in keys]
            else:
                info=[(m,round(v["pixel_ap"]*100,2)) for m,v in r["metrics"].items()]
            print("done",name,n,k,info,round(r["seconds"],2),flush=True)
        return records
    d=phase("development",dev)
    policies={"previous":previous}
    for name in ("core","stable"):
        policies[name]={c:r["decision"][name] for c,r in d.items()}
    plan=dict(config=config,policies=policies,
              dev_records={k:digest(target/"development"/(k+".json")) for k in d})
    if (target/"frozen.json").exists():
        assert read(target/"frozen.json")==plan
    else:
        write(target/"frozen.json",plan)
    print("LOCKED",digest(target/"frozen.json"),Counter(policies["stable"].values()),flush=True)
    h=phase("holdout",held,policies)
    prev=read(Path("trial/summary.json"))["holdout"]["per_class"]
    err=max(abs(p["metrics"]["previous"][m]-prev[c]["selected"][m])
            for c,p in h.items() for m in p["metrics"]["previous"])
    errors=[]
    for c,r in h.items():
        orig=read(Path("trial/holdout")/(c+".json"))
        assert orig["paths"]==r["paths"]
        errors.extend(abs(a-b) for a,b in zip(orig["scores"],r["scores"]))
    summary=dict(config=config,macro=average(h,policies),selection=digest(target/"frozen.json"),
                 per_class={k:v["metrics"] for k,v in h.items()},
                 route_matches=sum(g==c for c,r in h.items() for g in r["groups"]),
                 max_score_error=max(errors),max_replay_error=err,
                 peak_mib=torch.cuda.max_memory_allocated()/2**20)
    write(target/"summary.json",summary)
    print("COMPLETE",summary["macro"],summary["max_replay_error"],flush=True)
