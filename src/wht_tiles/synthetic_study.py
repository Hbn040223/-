"""Dual frozen baselines and a train-only residual segmentation head. No per-class tuning."""
from collections import defaultdict
from pathlib import Path
import time
import cv2
import numpy as np
import torch
from tile_bank import DATA,PROJECT,SPLIT_HASH,digest,read,write
from stability_study import average,truth,fetch,image_metrics,pixel_metrics,ev
from focus_maps import normal_prints,signals,combine
from surface_maps import baseline,updated
from stable_maps import raw_predictions
from calibration_choice import decide,BRANCHES
from synthetic import fit,LocalHead,local_probability,fuse,STRENGTH

MODES=tuple(STRENGTH)


def run(target,surface,model):
    recipe=read(surface/"frozen.json")["recipe"]
    info=read(target/"fit.json") if (target/"fit.json").exists() else fit(target,model)
    assert info["source"]==digest(target/"synthetic.py") and info["sha"]==digest(target/"synthetic.pt")
    assert info["order"]==digest(Path("references.json"))
    print("FITTED",info["seconds"],info["parameters"],info["bytes"],flush=True)
    state=torch.load(target/"synthetic.pt",weights_only=True,map_location="cpu")
    head=LocalHead()
    head.load_state_dict(state,strict=True)
    head.requires_grad_(False).eval().cuda()
    evaluate(target,surface,model,recipe,normal_prints(DATA),head)


@torch.inference_mode()
def infer(model,im,recipe,templates,head,choices):
    parts=raw_predictions(model,im)
    score,group,base,rgb,_,thumb,normals,_=parts
    prob=local_probability(head,thumb,normals)
    prob=cv2.resize(prob,im.size)
    assert np.isfinite(prob).all() and 0<=prob.min() and prob.max()<=1
    fields={}
    for branch,modes in choices.items():
        field=base
        if branch=="full":
            key,first,second=recipe.get(group,["baseline","keep","keep"])
            field=baseline(model,parts,key)
            if first!="keep":
                field=next(m for k,m in combine(field,signals(group,rgb,templates)) if k==first)
            field=updated(parts,field,second)
        for mode in modes:
            fields[branch+"_"+mode]=fuse(field,prob,mode)
    return score,group,fields


def evaluate_group(rows,choices,model,recipe,templates,head):
    maps=defaultdict(list)
    masks,scores,groups=[],[],[]
    for i,(row,im) in enumerate(zip(rows,fetch(rows),strict=True),1):
        score,g,fields=infer(model,im,recipe,templates,head,choices)
        groups.append(g)
        scores.append(score)
        mask=truth(row,im.size)
        masks.append(mask)
        for k,field in fields.items():
            assert field.shape==im.size[::-1] and np.isfinite(field).all()
            assert 0<=field.min() and field.max()<=1
            small=ev._resize_amap(field,*mask.shape) if field.shape!=mask.shape else field.astype(np.float64)
            maps[k].append(small)
        if i%50==0:
            print("progress",i,len(rows),flush=True)
    images=image_metrics(rows,scores)
    metrics={}
    for name,fields in maps.items():
        other="clean_"+name[-1]
        if other in metrics and all(np.array_equal(a,b) for a,b in zip(maps[other],fields,strict=True)):
            metrics[name]=metrics[other]
        else:
            metrics[name]=dict(**pixel_metrics(fields,masks,ev),**images)
        assert all(np.isfinite(v) for v in metrics[name].values())
    return dict(metrics=metrics,scores={"image":scores},groups=groups)


@torch.inference_mode()
def evaluate(target,surface,model,recipe,templates,head):
    src=PROJECT/"项目记录/第二阶段/验证划分.json"
    assert digest(src)==SPLIT_HASH
    split=read(src)
    all_dev={r["image"]:r for r in split["development"]}
    first=read(Path("dev536.json"))
    assert len(all_dev)==1760 and len(set(first))==len(first)==536 and set(first)<=all_dev.keys()
    assert not set(all_dev).intersection(r["image"] for r in split["holdout"])
    names=["run_synthetic.py","synthetic.py","synthetic_study.py"]
    previous=target.parent/"wht_calibration_v1"/"summary.json"
    prior=read(previous)["pilot"]["per_class"]
    config=dict(prior=digest(previous),code={k:digest(target/k) for k in names},base=digest(surface/"frozen.json"),
                stats=digest(target/"synthetic.pt"),split=SPLIT_HASH,pilot=digest(Path("dev536.json")))
    def phase(name,rows,choices,lock=None):
        groups=defaultdict(list)
        for row in rows:
            groups[row["category"]].append(row)
        folder=target/name
        folder.mkdir(exist_ok=True)
        records={}
        max_error=0.
        for i,c in enumerate(sorted(groups,key=lambda c:(len(groups[c]),c)),1):
            dest=folder/(c+".json")
            cases=groups[c]
            paths=[row["image"] for row in cases]
            if not dest.exists():
                print("start",name,i,c,len(paths),flush=True)
                t=time.monotonic()
                rec=evaluate_group(cases,choices,model,recipe,templates,head)
                rec.update(config=config,seconds=time.monotonic()-t,choices=choices,paths=paths,selection=lock)
                write(dest,rec)
            item=read(dest)
            assert item["paths"]==paths and item["config"]==config and item["selection"]==lock
            assert item["choices"]==choices
            if name=="pilot":
                old=read(Path("trial/development")/(c+".json"))
                assert set(old["paths"])==set(paths)
                for b in BRANCHES:
                    a=b+"_A"
                    max_error=max(max_error,max(abs(prior[c][a][k]-v) for k,v in item["metrics"][a].items()))
                prev=old["metrics"]["baseline"]
                baseline=item["metrics"]["clean_A"]
                max_error=max(max_error,max(abs(prev[k]-v) for k,v in baseline.items()))
            if name!="pilot" and "full" in choices:
                old=read(surface.parent/"wht_global30_v4"/name/(c+".json"))
                assert old["paths"]==paths
                max_error=max(max_error,max(abs(old["metrics"]["previous"][k]-v)
                              for k,v in item["metrics"]["full_A"].items()))
            records[c]=item
            print("done",name,i,c,[round(v["pixel_ap"]*100,2) for v in item["metrics"].values()],
                  round(item["seconds"],1),flush=True)
        assert max_error<1e-5,max_error
        perf={c:r["metrics"] for c,r in records.items()}
        result=dict(samples=len(rows),choices=choices,macro=average(records,next(iter(perf.values())).keys()),
                    per_class=perf,replay_error=max_error,decision=decide(perf,choices),
                    records={c:digest(folder/(c+".json")) for c in groups})
        print("RESULT",name,{k:[round(100*v[m],3) for m in ("pixel_ap","image_ap","weighted")]
                            for k,v in result["macro"].items()},flush=True)
        return result

    def advance(current,stage):
        path=target/(stage+"_decision.json")
        decision={b:["A",v["selected"][-1]] for b,v in current["decision"].items() if not v["selected"].endswith("_A")}
        obj=dict(config=config,records=current["records"],selection=decision,decision=current["decision"])
        if path.exists():
            assert read(path)==obj
        else:
            write(path,obj)
        print("LOCKED",stage,decision,flush=True)
        return decision,digest(path)

    pilot=phase("pilot",[all_dev[k] for k in first],{b:list(MODES) for b in BRANCHES})
    summary=dict(config=config,pilot=pilot)
    choices,lock=advance(pilot,"pilot")
    if choices:
        dev=phase("development",split["development"],choices,lock)
        summary["development"]=dev
        choices,lock=advance(dev,"development")
        if choices:
            summary["holdout"]=phase("holdout",split["holdout"],choices,lock)
    summary["peak_mib"]=torch.cuda.max_memory_allocated()/2**20
    write(target/"summary.json",summary)
    print("COMPLETE",list(summary),flush=True)
