"""Full paired replay and regression audit of the four integrated refinements."""
from collections import Counter,defaultdict,deque
from concurrent.futures import ThreadPoolExecutor
from time import monotonic
import cv2
import numpy as np
import torch

from tile_bank import PROJECT,DATA,SPLIT_HASH,digest,read,write
from stability_study import ev,truth,load_one,image_metrics,pixel_metrics,average
from focus_maps import normal_prints
from surface_maps import predict as frozen_predict
from integrated12 import predict,TARGETS
from multi10_score import diagnostics

NAMES = ("original","integrated")


def reduce_pair(row,image_size,original,final):
    mask = truth(row,image_size)
    def reduce(field):
        assert field.shape==image_size[::-1] and np.isfinite(field).all()
        assert 0<=field.min() and field.max()<=1
        return ev._resize_amap(field,*mask.shape) if field.shape!=mask.shape else field.astype(np.float64)
    a = reduce(original)
    b = a if final is original else reduce(final)
    return mask,a,b


def replay(model,recipe,templates,rows,old,dec,cpu):
    inputs,outputs = deque(),deque()
    maps,scores,routes,changed = [],[],[],[]
    assert [r["image"] for r in rows]==old["paths"]
    for j,row in enumerate(rows):
        if j==0:
            inputs.extend(dec.submit(load_one,r) for r in rows[:5])
        image = inputs.popleft().result()
        if j+5<len(rows):
            inputs.append(dec.submit(load_one,rows[j+5]))
        score,route,a,b = predict(model,image,recipe,templates,compare=True)
        assert route==old["routes"][j] and abs(score-old["scores"][j])<1e-6,(j,route,score)
        if route not in TARGETS:
            assert a is b
        if j==0:
            # Check the public single-output path and the archived independent baseline.
            s,field = predict(model,image,recipe,templates)
            t,original = frozen_predict(model,image,recipe,templates)
            assert s==score==t and np.array_equal(field,b) and np.array_equal(original,a),route
            del field,original
        scores.append(score)
        routes.append(route)
        changed.append(a is not b and not np.array_equal(a,b))
        outputs.append(cpu.submit(reduce_pair,row,image.size,a,b))
        if len(outputs)>=4:
            maps.append(outputs.popleft().result())
        if (j+1)%75==0:
            print("progress",row["category"],j+1,len(rows),flush=True)
    maps.extend(job.result() for job in outputs)
    return maps,scores,routes,changed


def score_and_save(path,cfg,rows,old,maps,scores,routes,changed):
    masks,a,b = map(list,zip(*maps,strict=True))
    whole = image_metrics(rows,scores)
    components = []
    for mask in masks:
        if mask.any():
            _,idx,cc,_ = cv2.connectedComponentsWithStats(mask.astype("u1"),connectivity=8)
            components.append((idx,cc[1:,cv2.CC_STAT_AREA]))
        else:
            components.append(None)
    metrics,points = {},{}
    for name,fields in zip(NAMES,(a,b),strict=True):
        if name=="integrated" and not any(changed):
            metrics[name],points[name] = metrics["original"],points["original"]
        else:
            metrics[name] = dict(**pixel_metrics(fields,masks,ev),**whole)
            points[name] = diagnostics(fields,masks,components)
    err = {k:abs(metrics["original"][k]-v) for k,v in old["metrics"]["previous"].items()}
    assert max(err.values())<1e-5,(path,err)
    write(path,dict(config=cfg,paths=old["paths"],scores=scores,routes=routes,changed=changed,
                    metrics=metrics,points=points,errors=err,entry_checked=True,
                    max_score_error=max(abs(x-y) for x,y in zip(scores,old["scores"],strict=True))))
    print("scored",path.stem,len(rows),sum(changed),[round(v["pixel_ap"]*100,4)
          for v in metrics.values()],[round(v["pixel_f1"]*100,4) for v in metrics.values()],flush=True)


def run(target,surface,model):
    split = PROJECT/"项目记录/第二阶段/验证划分.json"
    assert digest(split)==SPLIT_HASH
    data = read(split)
    dev = defaultdict(list)
    for row in data["development"]:
        dev[row["category"]].append(row)
    paths = {r["image"] for r in data["development"]}
    assert len(paths)==len(data["development"])==1760
    assert paths.isdisjoint(r["image"] for r in data["holdout"])
    assert len(dev)==30 and set(dev)==set(model.groups)
    order = list(TARGETS)+sorted(set(dev)-set(TARGETS),key=lambda c:(-len(dev[c]),c))
    files = ("run_integrated12.py","integrated12.py","integrated12_study.py","structure_refine.py",
             "shortcrack.py","match8_local.py","multi10_score.py","run_multi10.py")
    cfg = dict(split=SPLIT_HASH,recipe=digest(surface/"frozen.json"),targets=list(TARGETS),
               code={k:digest(target/k) for k in files})
    recipe = read(surface/"frozen.json")["recipe"]
    templates = normal_prints(DATA)
    archive = target.parent/"wht_global30_v4"/"development"
    dest = target/"metrics"
    dest.mkdir(exist_ok=True)
    pending = None
    start = monotonic()
    count = 0
    with ThreadPoolExecutor(3) as dec, ThreadPoolExecutor(2) as cpu, ThreadPoolExecutor(1) as scorer:
        for c in order:
            rows = dev[c]
            path = dest/(c+".json")
            old = read(archive/(c+".json"))
            assert old["config"]["base"]==cfg["recipe"] and old["config"]["split"]==SPLIT_HASH
            if not path.exists():
                print("start",c,len(rows),count,round(monotonic()-start,1),flush=True)
                result = replay(model,recipe,templates,rows,old,dec,cpu)
                if pending is not None:
                    pending.result()
                pending = scorer.submit(score_and_save,path,cfg,rows,old,*result)
                del result
            count += len(rows)
        if pending is not None:
            pending.result()
    records = {c:read(dest/(c+".json")) for c in order}
    for c,r in records.items():
        assert r["config"]==cfg and r["paths"]==[row["image"] for row in dev[c]]
    result = dict(config=cfg,macro=average(records,NAMES),per_class=records,
                  peak_mib=torch.cuda.max_memory_allocated()/2**20)
    write(target/"summary.json",result)
    print("COMPLETE",count,round(monotonic()-start,1),digest(target/"summary.json"),flush=True)
