"""Full 30-category paired benchmark. Freeze one algorithm before the holdout pass."""
from collections import defaultdict,deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time

import numpy as np
import torch
from tile_bank import DATA,PROJECT,SPLIT_HASH,read,write,digest
from focus_maps import normal_prints
from stability_study import load_one,truth,ev,image_metrics,pixel_metrics,average
from global_maps import ALL,BASE,OPTIONS,evaluate_image
from global_choice import select,CANDIDATES


def samples(rows):
    def load(row):
        im=load_one(row)
        return im,truth(row,im.size)
    with ThreadPoolExecutor(2) as pool:
        queue=deque()
        stream=iter(rows)
        for _ in range(min(3,len(rows))):
            queue.append(pool.submit(load,next(stream)))
        while queue:
            current=queue.popleft().result()
            row=next(stream,None)
            if row is not None:
                queue.append(pool.submit(load,row))
            yield current


def evaluate(rows,model,recipe,templates,methods):
    fields={method:[] for method in methods}
    masks,scores,routes=[],[],[]
    for i,(im,mask) in enumerate(samples(rows),1):
        score,group,outputs=evaluate_image(model,im,recipe,templates,set(methods))
        masks.append(mask)
        scores.append(score)
        routes.append(group)
        for method,m in outputs:
            assert m.shape==im.size[::-1] and np.isfinite(m).all() and 0<=m.min() and m.max()<=1
            reduced=ev._resize_amap(m,*mask.shape) if mask.shape!=m.shape else m.astype(np.float64)
            fields[method].append(reduced)
        if i%40==0:
            print("progress",i,len(rows),flush=True)
    assert len(rows)==len(scores) and all(len(v)==len(rows) for v in fields.values())
    whole=image_metrics(rows,scores)
    result={}
    for name in methods:
        result[name]=dict(**pixel_metrics(fields.pop(name),masks,ev),**whole)
        assert all(np.isfinite(v) for v in result[name].values())
    return dict(metrics=result,scores=scores,routes=routes)


def split_rows():
    src=PROJECT/"项目记录/第二阶段/验证划分.json"
    assert digest(src)==SPLIT_HASH
    split=read(src)
    def group(key,count,classes):
        rows=defaultdict(list)
        for r in split[key]:
            rows[r["category"]].append(r)
        assert len(rows)==classes and len(split[key])==len({r["image"] for r in split[key]})==count
        assert all({r["label"] for r in batch}=={0,1} for batch in rows.values())
        return dict(sorted(rows.items(),key=lambda pair:(len(pair[1]),pair[0])))
    dev=group("development",1760,30)
    held=group("holdout",448,29)
    assert set(dev)-set(held)=={"webbing"}
    assert {q["image"] for q in split["development"]}.isdisjoint(q["image"] for q in split["holdout"])
    return dev,held


@torch.inference_mode()
def run(target,surface,model):
    assert CANDIDATES==OPTIONS
    dev,held=split_rows()
    parent=read(surface/"frozen.json")
    recipe=parent["recipe"]
    assert set(recipe)==set(held)
    assert set(model.groups)==set(dev)
    templates=normal_prints(DATA)
    source=["run_global.py","global_maps.py","global_study.py","global_choice.py"]
    config=dict(code={name:digest(target/name) for name in source},split=SPLIT_HASH,
                base=digest(surface/"frozen.json"),base_summary=digest(surface/"summary.json"),
                labels=[digest(p) for p in sorted((DATA/"nameplate7/train/good").glob("*.png"))])
    print("Data checked",len(dev),sum(map(len,dev.values())),len(held),sum(map(len,held.values())),flush=True)
    lock=target/"frozen.json"
    def phase(name,groups,methods):
        folder=target/name
        folder.mkdir(exist_ok=True)
        expected=None if name=="development" else digest(lock)
        records={}
        for n,(c,rows) in enumerate(groups.items(),1):
            dst=folder/(c+".json")
            paths=[r["image"] for r in rows]
            if not dst.exists():
                print("start",name,n,c,len(rows),flush=True)
                t=time.monotonic()
                record=evaluate(rows,model,recipe,templates,methods)
                record.update(config=config,selection=expected,paths=paths,seconds=time.monotonic()-t)
                write(dst,record)
            item=read(dst)
            assert item["config"]==config and item["selection"]==expected and item["paths"]==paths
            assert list(item["metrics"])==list(methods)
            records[c]=item
            print("done",name,n,c,[round(item["metrics"][k]["pixel_ap"]*100,2) for k in methods],
                  round(item["seconds"],1),flush=True)
        return records

    d=phase("development",dev,ALL)
    decision=select(d)
    plan=dict(config=config,recipe=recipe,**decision,records={c:digest(target/"development"/(c+".json")) for c in d})
    if lock.exists():
        assert read(lock)==plan
    else:
        write(lock,plan)
    print("LOCKED",digest(lock),"selected",plan["selected"],"challenger",plan["challenger"],flush=True)
    print("DEV",[(k,round(v["pixel_ap"]*100,4)) for k,v in average(d,ALL).items()],flush=True)
    test_methods=(BASE,decision["challenger"])
    h=phase("holdout",held,test_methods)
    previous=read(surface/"summary.json")["per_class"]
    err=max(abs(h[c]["metrics"][BASE][k]-v) for c in h for k,v in previous[c]["surface"].items())
    errors=[]
    for c,item in h.items():
        old=read(surface.parent/"wht_focus60_v2"/"holdout"/(c+".json"))
        assert old["paths"]==item["paths"] and old["groups"]==item["routes"]
        errors.extend(abs(a-b) for a,b in zip(old["scores"],item["scores"],strict=True))
    def pack(records,methods):
        return dict(macro=average(records,methods),per_class={c:r["metrics"] for c,r in records.items()},
                    samples=sum(len(x["paths"]) for x in records.values()),
                    matches=sum(c==g for c,v in records.items() for g in v["routes"]))
    result=dict(config=config,selection=digest(lock),development=pack(d,ALL),holdout=pack(h,test_methods),
                max_metric_error=err,max_score_error=max(errors),peak_mib=torch.cuda.max_memory_allocated()/2**20)
    write(target/"summary.json",result)
    print("COMPLETE",result["holdout"]["macro"],err,flush=True)
