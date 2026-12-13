"""Paired, RGB-to-contour timing, with frozen routes and development images only."""
from pathlib import Path
from time import perf_counter
import argparse
import json
import csv
import hashlib
import cv2
import numpy as np
from PIL import Image
import torch
from runtime_c import Runtime, setup, RECIPE_HASH
from tile_bank import write, read, digest
from rebuild_c import VENDOR


def sample(rt, im, fast, threshold):
    torch.cuda.synchronize()
    start=perf_counter()
    score,m=rt.predict(im,fast)
    contours,_=cv2.findContours((m>=threshold).astype("uint8"),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    polygons=[cv2.approxPolyDP(c,1.,True).reshape(-1,2).tolist() for c in contours]
    torch.cuda.synchronize()
    return (perf_counter()-start)*1000,score,m,[p for p in polygons if len(p)>=3]


def stats(rows):
    summary={"n":len(rows),"exact":sum(r["exact"] for r in rows),
             "max_delta":max(r["delta"] for r in rows)}
    for tag in ("ref","fast"):
        x=np.array([r[tag] for r in rows])
        summary.update({tag+"_mean":float(x.mean()),tag+"_median":float(np.median(x)),
                tag+"_p95":float(np.percentile(x,95)),tag+"_max":float(x.max()),
                tag+"_over100":int((x>100).sum())})
    return summary


def main():
    p=argparse.ArgumentParser()
    for k in ("bank","data","split","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--threshold",type=float,default=.5)
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    setup()
    rows=read(a.split)
    paths=read(VENDOR/"development.json")
    if sorted(paths)!=sorted(r["image"] for r in rows["development"]) or len(set(paths))!=1760:
        raise ValueError("Unexpected development set")
    if set(paths).intersection(r["image"] for r in rows["holdout"]):
        raise ValueError("Holdout overlap")
    a.out.mkdir(parents=True,exist_ok=a.resume)
    rt=Runtime(a.bank,a.data)
    info=dict(model=rt.parent,recipe=RECIPE_HASH,split=digest(a.split),torch=torch.__version__,
              device=torch.cuda.get_device_name(),cv2=cv2.__version__,threshold=a.threshold,
              source={s.name:digest(s) for s in Path(__file__).parent.glob("*.py")})
    config=a.out/"run.json"
    if a.resume and info!=read(config):
        raise ValueError("Resume configuration mismatch")
    write(config,info)
    all_rows=[]
    cats=sorted(set(s.split("/")[0] for s in paths))
    for cat in cats:
        dst=a.out/cat
        dst.mkdir(exist_ok=a.resume)
        group=[s for s in paths if s.startswith(cat+"/")]
        if a.resume and (dst/"samples.json").exists():
            all_rows.extend(read(dst/"samples.json"))
            continue
        print("start",cat,flush=True)
        samples=[]
        with Image.open(a.data/group[0]) as img:
            im=img.convert("RGB")
            for mode in (False,True,False,True):
                sample(rt,im,mode,a.threshold)
        for i,path in enumerate(group):
            with Image.open(a.data/path) as img:
                im=img.convert("RGB")
            first=(i+cats.index(cat))%2
            pair={b:sample(rt,im,bool(b),a.threshold) for b in (first,1-first)}
            t,s,m,poly=pair[0]
            u,r,h,pol=pair[1]
            if m.shape!=(im.height,im.width) or h.shape!=m.shape or not np.isfinite(m).all() or not np.isfinite(h).all() or not (0<=s<=1 and 0<=r<=1):
                raise ValueError(path)
            same=np.array_equal(m,h)
            delta=0. if same else float(np.max(np.abs(m-h)))
            item=dict(image=path,ref=t,fast=u,score=s,fast_score=r,first=first,delta=delta,
                      exact=bool(same and s==r and poly==pol),polygons=len(poly))
            samples.append(item)
            # Store a compact diagnostic heatmap for independent local scoring.
            scale=512/max(m.shape)
            size=tuple(max(1,round(n*scale)) for n in m.shape[::-1])
            token=hashlib.sha256(path.encode()).hexdigest()[:20]
            np.save(dst/(token+".npy"),cv2.resize(h,size,interpolation=cv2.INTER_LINEAR),allow_pickle=False)
            del pair,m,h
        write(dst/"samples.json",samples)
        all_rows.extend(samples)
        print(cat,stats(samples),flush=True)
    if sorted(r["image"] for r in all_rows)!=sorted(paths):
        raise ValueError("Missing or duplicate predictions")
    summary=stats(all_rows)
    summary["peak_allocated_mib"]=torch.cuda.max_memory_allocated()/2**20
    summary["categories"]=len(cats)
    summary["per_category"]={k:stats([r for r in all_rows if r["image"].startswith(k+"/")]) for k in cats}
    write(a.out/"summary.json",summary)
    print("DONE",summary["n"],summary["exact"])


if __name__=="__main__":
    main()
