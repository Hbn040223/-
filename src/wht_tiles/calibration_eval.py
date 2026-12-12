"""Two baselines x four distance rules. A failed pilot cannot unlock holdout scoring."""
from collections import defaultdict
from pathlib import Path
import time
import numpy as np
import torch
from tile_bank import PROJECT,SPLIT_HASH,digest,read,write
from stability_study import truth,fetch,image_metrics,pixel_metrics,ev,average
from calibrated_maps import both
from calibration import MODES
from calibration_choice import decide,BRANCHES


def evaluate_group(rows,choices,model,recipe,templates,stats):
    modes=[k for k in MODES if any(k in v for v in choices.values())]
    full="full" in choices
    maps={b+"_"+k:[] for b in choices for k in choices[b]}
    masks=[]
    scores=defaultdict(list)
    groups=[]
    for i,(r,im) in enumerate(zip(rows,fetch(rows),strict=True),1):
        mask=truth(r,im.size)
        masks.append(mask)
        for k,score,a,b,g in both(model,im,recipe,templates,stats,modes,full):
            scores[k].append(score)
            if k=="A":
                groups.append(g)
            cached=None
            for branch,field in (("clean",a),("full",b)):
                name=branch+"_"+k
                if name in maps:
                    assert field.shape==im.size[::-1] and np.isfinite(field).all()
                    assert 0<=field.min() and field.max()<=1
                    if cached is None or field is not a:
                        cached=ev._resize_amap(field,*mask.shape) if field.shape!=mask.shape else field.astype(np.float64)
                    maps[name].append(cached)
        if i%50==0:
            print("progress",i,len(rows),flush=True)
    images={k:image_metrics(rows,v) for k,v in scores.items()}
    metrics={}
    for name,fields in maps.items():
        other="clean_"+name[-1]
        if other in metrics and all(x is y for x,y in zip(maps[other],fields,strict=True)):
            metrics[name]=metrics[other]
        else:
            metrics[name]=dict(**pixel_metrics(fields,masks,ev),**images[name[-1]])
        assert all(np.isfinite(v) for v in metrics[name].values())
    return dict(metrics=metrics,scores=scores,groups=groups)


@torch.inference_mode()
def evaluate(target,surface,model,recipe,templates,stats):
    src=PROJECT/"项目记录/第二阶段/验证划分.json"
    assert digest(src)==SPLIT_HASH
    split=read(src)
    all_dev={r["image"]:r for r in split["development"]}
    first=read(Path("dev536.json"))
    assert len(all_dev)==1760 and len(set(first))==len(first)==536 and set(first)<=all_dev.keys()
    assert not set(all_dev).intersection(r["image"] for r in split["holdout"])
    names=["run_calibration.py","calibration.py","calibrated_maps.py","calibration_study.py",
           "calibration_eval.py","calibration_choice.py"]
    config=dict(code={k:digest(target/k) for k in names},base=digest(surface/"frozen.json"),
                stats=digest(target/"calibration.pt"),split=SPLIT_HASH,pilot=digest(Path("dev536.json")))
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
                rec=evaluate_group(cases,choices,model,recipe,templates,stats)
                rec.update(config=config,seconds=time.monotonic()-t,choices=choices,paths=paths,selection=lock)
                write(dest,rec)
            item=read(dest)
            assert item["paths"]==paths and item["config"]==config and item["selection"]==lock
            assert item["choices"]==choices
            if name=="pilot":
                old=read(Path("trial/development")/(c+".json"))
                assert set(old["paths"])==set(paths)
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
