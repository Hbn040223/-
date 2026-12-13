"""Replay the frozen 60.75% recipe and the previous weak gate. No holdout access."""
from pathlib import Path
from time import monotonic
import cv2
import numpy as np
import torch

from tile_bank import DATA,PROJECT,SPLIT_HASH,digest,read,write
from stable_maps import raw_predictions
from surface_maps import baseline,updated
from focus_maps import normal_prints,signals,combine
from synthetic import LocalHead,local_probability,fuse
from stability_study import ev,fetch,truth,pixel_metrics,image_metrics

PRODUCTS=("infusion_bottle_bottom5","ceramic_wafer","air_conditioner_filter")


def infer(model,im,recipe,templates,head):
    parts=raw_predictions(model,im)
    score,group,_,rgb,_,thumb,normals,_=parts
    key,first,second=recipe.get(group,["baseline","keep","keep"])
    field=baseline(model,parts,key)
    if first!="keep":
        field=next(m for k,m in combine(field,signals(group,rgb,templates)) if k==first)
    field=updated(parts,field,second)
    p=cv2.resize(local_probability(head,thumb,normals),im.size)
    return score,group,field,p


def reduced(a,shape):
    return ev._resize_amap(a,*shape) if a.shape!=shape else a.astype(np.float64)


@torch.inference_mode()
def run(target,surface,model):
    source=PROJECT/"项目记录/第二阶段/验证划分.json"
    assert digest(source)==SPLIT_HASH
    split=read(source)
    dev={r["image"]:r for r in split["development"]}
    pilot=read(Path("dev536.json"))
    assert len(dev)==1760 and len(set(pilot))==len(pilot)==536 and set(pilot)<=dev.keys()
    assert set(dev).isdisjoint(r["image"] for r in split["holdout"])
    previous=target.parent/"wht_synthetic_v1"
    config=dict(split=SPLIT_HASH,source=digest(previous/"summary.json"),recipe=digest(surface/"frozen.json"),
                code={n:digest(target/n) for n in ("run_heatmap.py","diagnose_heatmaps.py")})
    old=read(previous/"summary.json")["pilot"]["per_class"]
    recipe=read(surface/"frozen.json")["recipe"]
    templates=normal_prints(DATA)
    head=LocalHead()
    head.load_state_dict(torch.load(previous/"synthetic.pt",map_location="cpu",weights_only=True))
    head.requires_grad_(False).eval().cuda()
    summary={}
    for phase in ("pilot","extra"):
        for j,c in enumerate(PRODUCTS):
            key=phase+str(j)
            rows=([dev[p] for p in pilot if dev[p]["category"]==c] if phase=="pilot" else
                  [v for p,v in dev.items() if v["category"]==c and p not in pilot])
            assert len(rows)==(20 if phase=="pilot" else (14,93,53)[j])
            out=target/(key+".npz")
            meta=target/(key+".json")
            if meta.is_file():
                rec=read(meta)
                assert rec["config"]==config and rec["sha"]==digest(out)
                summary[key]=rec
                continue
            print("start",key,c,len(rows),flush=True)
            t=monotonic()
            base,oldmaps,probs,masks,scores,groups=[],[],[],[],[],[]
            for n,(r,im) in enumerate(zip(rows,fetch(rows),strict=True),1):
                score,g,h,p=infer(model,im,recipe,templates,head)
                mask=truth(r,im.size)
                masks.append(mask)
                scores.append(score)
                groups.append(g)
                base.append(reduced(h,mask.shape))
                oldmaps.append(reduced(fuse(h,p,"B"),mask.shape))
                probs.append(reduced(p,mask.shape).astype("f"))
                if n%10==0:
                    print("processed",key,n,round(monotonic()-t,1),flush=True)
            whole=image_metrics(rows,scores)
            metrics={k:dict(**pixel_metrics(v,masks,ev),**whole) for k,v in (("A",base),("B",oldmaps))}
            error=None
            if phase=="pilot":
                error=max(abs(v-old[c]["full_"+k][m]) for k in metrics for m,v in metrics[k].items())
                assert error<1e-5,(c,error)
            # Store only model outputs, no images or masks. Ground truth stays in the evaluation layer.
            np.savez_compressed(out,base=np.asarray(base,"f"),prob=np.asarray(probs,"f"),old=np.asarray(oldmaps,"f"))
            rec=dict(config=config,category=c,paths=[r["image"] for r in rows],groups=groups,
                     scores=scores,metrics=metrics,replay_error=error,sha=digest(out),seconds=monotonic()-t)
            write(meta,rec)
            summary[key]=rec
            print("SAVED",key,c,out.stat().st_size,round(rec["seconds"],1),"replay",error,flush=True)
    assert len(set(x for r in summary.values() for x in r["paths"]))==220
    write(target/"summary.json",summary)
    print("COMPLETE",flush=True)
