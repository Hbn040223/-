"""Run a matched 57.106% baseline and a development-only four-product refinement."""
from collections import defaultdict
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from tile_bank import DATA,PROJECT,SPLIT_HASH,read,digest,write
from stability_study import ev,truth,fetch,image_metrics,pixel_metrics,average
from robust_choice import subsets,metrics,histogram
from stable_maps import raw_predictions,generate
from focus_maps import TARGETS,normal_prints,signals,combine


def choose(perf):
    original=perf["keep"]
    folds=[k for k in original if k.startswith("omit")]
    assert len(folds)==5
    # Exact weights can switch between near-ties. Require a reproducible AP gain,
    # and near-best AP in at least three separate leave-one-fold-out refits.
    maxima={f:max(row[f]["ap"] for row in perf.values()) for f in folds}
    audit={}
    for method,results in perf.items():
        if method=="keep":
            continue
        delta={k:v["ap"]-original[k]["ap"] for k,v in results.items()}
        gain=delta["all"]
        stress=min(v for k,v in delta.items() if k!="all")
        f1=results["all"]["f1"]-original["all"]["f1"]
        wins=sum(delta[k]>0 for k in folds)
        close=sum(results[k]["ap"]>=maxima[k]-.025 for k in folds)
        med=float(np.median([delta[f] for f in folds]))
        allowed=gain>=.015 and f1>=-.01 and stress>=-.025 and wins>=4 and close>=3
        value=.35*gain+.35*med+.2*stress+.1*f1
        audit[method]=dict(allowed=allowed,ap_gain=gain,worst=stress,f1_gain=f1,wins=wins,
                           near_best=close,value=value)
    eligible=[k for k,v in audit.items() if v["allowed"]]
    selected=max(eligible,key=lambda k:audit[k]["value"]) if eligible else "keep"
    return dict(method=selected,audit=audit)


def original(model,image,recipe):
    parts=raw_predictions(model,image)
    group=parts[1]
    key=recipe.get(group,"baseline")
    heat=next(v for k,v in generate(model,parts,{key}) if k==key)
    return parts[0],group,parts[3],heat


def develop(model,rows,first,base,templates):
    folds=subsets(rows,first)
    # A tiny leftover group of three images is not used as a veto.
    folds={k:v for k,v in folds.items() if k not in ("extra","previous")
           or sum(rows[i]["label"] for i in v)>=5}
    bins=defaultdict(list)
    routes=[]
    for row,im in zip(rows,fetch(rows),strict=True):
        score,group,rgb,heat=original(model,im,base)
        routes.append(group)
        if group!=row["category"]:
            raise RuntimeError("Unexpected route on the development split")
        mask=truth(row,im.size)
        for name,m in combine(heat,signals(group,rgb,templates)):
            assert m.shape==rgb.shape[:2] and np.isfinite(m).all()
            small=ev._resize_amap(m,*mask.shape) if mask.shape!=m.shape else m
            bins[name].append(histogram(np.clip(small,0,1),mask))
    perf={k:metrics(b,folds) for k,b in bins.items()}
    return dict(metrics=perf,subsets=folds,decision=choose(perf),routes=routes)


def test(model,rows,base,recipe,templates):
    maps={"previous":[],"focus":[]}
    masks,scores,groups,actions=[],[],[],[]
    for r,im in zip(rows,fetch(rows),strict=True):
        score,g,rgb,field=original(model,im,base)
        ref,k=recipe.get(g,["baseline","keep"])
        assert ref==base.get(g,"baseline")
        scores.append(score)
        groups.append(g)
        actions.append(k)
        mask=truth(r,im.size)
        masks.append(mask)
        def resize(m):
            assert m.shape==rgb.shape[:2] and np.isfinite(m).all() and 0<=m.min() and m.max()<=1
            return ev._resize_amap(m,*mask.shape) if m.shape!=mask.shape else m.astype(np.float64)
        before=resize(field)
        maps["previous"].append(before)
        if k=="keep":
            after=before
        else:
            updated=next(m for key,m in combine(field,signals(g,rgb,templates)) if key==k)
            after=resize(updated)
        maps["focus"].append(after)
    whole=image_metrics(rows,scores)
    values={"previous":dict(**pixel_metrics(maps["previous"],masks,ev),**whole)}
    if set(actions)=={"keep"}:
        values["focus"]=values["previous"]
    else:
        values["focus"]=dict(**pixel_metrics(maps["focus"],masks,ev),**whole)
    return dict(metrics=values,groups=groups,scores=scores,methods=actions)


@torch.inference_mode()
def run(target,prev,model):
    splitpath=PROJECT/"项目记录/第二阶段/验证划分.json"
    assert digest(splitpath)==SPLIT_HASH
    split=read(splitpath)
    base=read(prev/"recipe.json")
    first=set(read(Path("dev536.json")))
    assert len(first)==536
    dev={c:[r for r in split["development"] if r["category"]==c] for c in TARGETS}
    testset=defaultdict(list)
    for row in split["holdout"]:
        testset[row["category"]].append(row)
    dpaths={r["image"] for v in dev.values() for r in v}
    hpaths={r["image"] for r in split["holdout"]}
    assert len(dpaths)==167 and len(hpaths)==448 and not dpaths.intersection(hpaths)
    assert set(base)==set(testset) and len(base)==29
    templates=normal_prints(DATA)
    names=["run_focus.py","focus_maps.py","focus_study.py"]
    config=dict(code={k:digest(target/k) for k in names},base=digest(prev/"recipe.json"),
                split=SPLIT_HASH,templates=[digest(p) for p in sorted((DATA/"nameplate7/train/good").glob("*.png"))])
    def phase(part,rows_by_cat,recipe=None):
        records={}
        folder=target/part
        folder.mkdir(exist_ok=True)
        frozen=None if recipe is None else digest(target/"frozen.json")
        for n,(c,rows) in enumerate(rows_by_cat.items(),1):
            path=folder/(c+".json")
            paths=[r["image"] for r in rows]
            if not path.exists():
                print("start",part,n,c,len(paths),flush=True)
                start=time.monotonic()
                if recipe is None:
                    x=develop(model,rows,first,base,templates)
                else:
                    x=test(model,rows,base,recipe,templates)
                x.update(paths=paths,config=config,selection=frozen,seconds=time.monotonic()-start)
                write(path,x)
            item=read(path)
            assert item["config"]==config and item["paths"]==paths and item["selection"]==frozen
            records[c]=item
            if recipe is None:
                k=item["decision"]["method"]
                values=[k]+[round(item["metrics"][a]["all"]["ap"]*100,3) for a in ("keep",k)]
            else:
                values=[round(item["metrics"][a]["pixel_ap"]*100,3) for a in ("previous","focus")]
            print("done",part,n,c,values,round(item["seconds"],1),flush=True)
        return records
    d=phase("development",dev)
    recipe={c:[k,d[c]["decision"]["method"] if c in d else "keep"] for c,k in base.items()}
    plan=dict(config=config,recipe=recipe,records={c:digest(target/"development"/(c+".json")) for c in d})
    lock=target/"frozen.json"
    if lock.exists():
        assert read(lock)==plan
    else:
        write(lock,plan)
    print("LOCKED",digest(lock),flush=True)
    data={c:testset[c] for c in [*TARGETS,*sorted(set(base)-set(TARGETS),key=lambda c:(len(testset[c]),c))]}
    h=phase("holdout",data,recipe)
    old=read(prev/"gate.json")
    assert base==old["recipe"]
    err=max(abs(h[c]["metrics"]["previous"][k]-v) for c in h for k,v in old["per_class"][c].items())
    errors=[]
    for c,item in h.items():
        ref=read(prev/"holdout"/(c+".json"))
        assert ref["paths"]==item["paths"] and ref["groups"]==item["groups"]
        errors.extend(abs(a-b) for a,b in zip(ref["scores"],item["scores"],strict=True))
    summary=dict(config=config,selection=digest(lock),macro=average(h,["previous","focus"]),
                 per_class={c:item["metrics"] for c,item in h.items()},max_score_error=max(errors),
                 replay_error=err,route_matches=sum(g==c for c,r in h.items() for g in r["groups"]),
                 peak_mib=torch.cuda.max_memory_allocated()/2**20)
    write(target/"summary.json",summary)
    print("COMPLETE",summary["macro"],err,flush=True)
