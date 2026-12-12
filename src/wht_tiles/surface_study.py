"""Predefined extension of the four-product trial. Recompute only the two affected routes."""
from collections import defaultdict
from pathlib import Path
import time
import cv2
import numpy as np
import torch
from tile_bank import PROJECT,SPLIT_HASH,read,write,digest
from robust_choice import expand,subsets,histogram,metrics
from stable_maps import raw_predictions
from focus_maps import combine
from focus_study import choose
from stability_study import truth,fetch,ev,average,image_metrics,pixel_metrics
from surface_maps import TARGETS,local_signals,baseline,updated


def study(rows,model,key,first,method=None):
    dev=method is None
    bins=defaultdict(list)
    prev,new,masks,routes,scores=[],[],[],[],[]
    for row,im in zip(rows,fetch(rows),strict=True):
        parts=raw_predictions(model,im)
        routes.append(parts[1])
        assert parts[1]==row["category"]
        scores.append(parts[0])
        m=baseline(model,parts,key)
        mask=truth(row,im.size)
        if dev:
            for name,field in combine(m,local_signals(parts)):
                small=cv2.resize(field,mask.shape[::-1],interpolation=cv2.INTER_LINEAR)
                bins[name].append(histogram(small.clip(0,1),mask))
        else:
            def resize(field):
                assert np.isfinite(field).all() and field.shape==im.size[::-1]
                assert 0<=field.min() and field.max()<=1
                return ev._resize_amap(field,*mask.shape) if field.shape!=mask.shape else field.astype("d")
            masks.append(mask)
            prev.append(resize(m))
            new.append(resize(updated(parts,m,method)) if method!="keep" else prev[-1])
    if dev:
        folds=subsets(rows,first)
        folds={k:v for k,v in folds.items() if k not in ("previous","extra")
               or sum(rows[i]["label"] for i in v)>=5}
        perf={k:metrics(v,folds) for k,v in bins.items()}
        return dict(metrics=perf,decision=choose(perf),routes=routes,subsets=folds)
    whole=image_metrics(rows,scores)
    before=dict(**pixel_metrics(prev,masks,ev),**whole)
    after=dict(**pixel_metrics(new,masks,ev),**whole) if method!="keep" else before
    return dict(metrics=dict(focus=before,surface=after),routes=routes,scores=scores)


@torch.inference_mode()
def run(target,focus,model):
    splitpath=PROJECT/"项目记录/第二阶段/验证划分.json"
    assert digest(splitpath)==SPLIT_HASH
    split=read(splitpath)
    first=set(read(Path("dev536.json")))
    recipe=read(focus/"frozen.json")["recipe"]
    summary=read(focus/"summary.json")
    assert summary["replay_error"]<1e-6 and summary["route_matches"]==448
    assert recipe["wafer2"]==["baseline","keep"] and recipe["capacitor1"]==["support","keep"]
    config=dict(code={p:digest(target/p) for p in ("run_surface.py","surface_maps.py","surface_study.py")},
                parent=digest(focus/"frozen.json"),base=digest(focus/"summary.json"),split=SPLIT_HASH)
    dev={}
    for c in TARGETS:
        rows=[r for r in split["development"] if r["category"]==c]
        # Include every normal example; retain original 20 development examples.
        keep=first|{r["image"] for r in rows if not r["label"]}
        dev[c]=expand(rows,keep,cap=88)
    assert sum(map(len,dev.values()))==175
    held={c:[r for r in split["holdout"] if r["category"]==c] for c in TARGETS}
    assert sum(map(len,held.values()))==72
    assert {r["image"] for v in dev.values() for r in v}.isdisjoint(
        {r["image"] for r in split["holdout"]})
    def phase(part,data,plan=None):
        folder=target/part
        folder.mkdir(exist_ok=True)
        records={}
        for c,rows in data.items():
            path=folder/(c+".json")
            selection=digest(target/"frozen.json") if plan else None
            paths=[r["image"] for r in rows]
            if not path.exists():
                print("start",part,c,len(rows),flush=True)
                t=time.monotonic()
                out=study(rows,model,recipe[c][0],first,plan["recipe"][c][2] if plan else None)
                out.update(config=config,seconds=time.monotonic()-t,paths=paths,selection=selection)
                write(path,out)
            item=read(path)
            assert item["config"]==config and item["selection"]==selection and item["paths"]==paths
            if plan:
                original=read(focus/"holdout"/(c+".json"))
                assert item["paths"]==original["paths"] and item["routes"]==original["groups"]
                assert max(abs(a-b) for a,b in zip(item["scores"],original["scores"],strict=True))<1e-6
                assert all(abs(v-original["metrics"]["focus"][k])<1e-6 for k,v in item["metrics"]["focus"].items())
                msg=[round(v["pixel_ap"]*100,3) for v in item["metrics"].values()]
            else:
                k=item["decision"]["method"]
                msg=[k]+[round(item["metrics"][name]["all"]["ap"]*100,3) for name in ("keep",k)]
            records[c]=item
            print("done",part,c,msg,round(item["seconds"],1),flush=True)
        return records
    d=phase("development",dev)
    final={c:v+[d[c]["decision"]["method"] if c in d else "keep"] for c,v in recipe.items()}
    plan=dict(config=config,recipe=final,records={c:digest(target/"development"/(c+".json")) for c in d})
    if (target/"frozen.json").exists():
        assert read(target/"frozen.json")==plan
    else:
        write(target/"frozen.json",plan)
    print("LOCKED",digest(target/"frozen.json"),flush=True)
    h=phase("holdout",held,plan)
    for c,v in summary["per_class"].items():
        if c not in h:
            h[c]=dict(metrics=dict(focus=v["focus"],surface=v["focus"]))
    result=dict(config=config,selection=digest(target/"frozen.json"),per_class={c:v["metrics"] for c,v in h.items()},
                macro=average(h,["focus","surface"]),recomputed=72,reused=376)
    write(target/"summary.json",result)
    print("COMPLETE",result["macro"],flush=True)
