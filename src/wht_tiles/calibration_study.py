"""Launch a matched timing pilot, train-only calibration and downstream evaluation."""
from pathlib import Path
from time import perf_counter,sleep,monotonic
import cv2
import numpy as np
import torch
from tile_bank import PROJECT,DATA,SPLIT_HASH,read,write,digest
from focus_maps import normal_prints
from surface_maps import predict as old_predict
from stability_study import load_one
from calibration import fit,MODES
from calibrated_maps import both,predict


def contours(m):
    shapes,_=cv2.findContours((m>=.5).astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    polygons=[]
    for shape in shapes:
        points=cv2.approxPolyDP(shape,1.,True).reshape(-1,2)
        if len(points)>=3:
            polygons.append({"category_Name":"1","id":len(polygons)+1,
                             "type":"polygon","segmentation":[points.reshape(-1).tolist()]})
    return polygons


def timed(fn,im):
    torch.cuda.synchronize()
    t=perf_counter()
    score,m=fn(im)
    if not (0<=score<=1 and m.shape==im.size[::-1] and np.isfinite(m).all() and 0<=m.min() and m.max()<=1):
        raise ValueError("invalid output")
    polygons=contours(m)
    torch.cuda.synchronize()
    return 1000*(perf_counter()-t),score,m


def timing(target,model,recipe,templates,stats=None):
    source=PROJECT/"项目记录/第二阶段/验证划分.json"
    assert digest(source)==SPLIT_HASH
    dev=read(source)["development"]
    files=[next(r for r in dev if r["category"]==c and r["label"]==y)
           for c in sorted({r["category"] for r in dev}) for y in (0,1)]
    assert len(files)==60
    fn={"wcoat":model.detector.predict,"surface":lambda im: old_predict(model,im,recipe,templates)}
    if stats is not None:
        fn.update({"D_clean":lambda im:predict(model,im,recipe,templates,stats,"D",False),
                   "D_full":lambda im:predict(model,im,recipe,templates,stats,"D",True)})
    rows=[]
    print("timing start",list(fn),flush=True)
    for i,row in enumerate(files):
        im=load_one(row)
        if i==0:
            for f in fn.values():
                for _ in range(3):
                    timed(f,im)
        run=dict(image=row["image"],ms={})
        order=list(fn)
        order=order[i%len(order):]+order[:i%len(order)]
        saved={}
        for key in order:
            elapsed,score,m=timed(fn[key],im)
            run["ms"][key]=elapsed
            if stats is not None and key in ("surface","wcoat"):
                saved[key]=(score,m)
        if stats is not None:
            _,s,a,b,g=next(both(model,im,recipe,templates,stats,("A",)))
            assert saved["wcoat"][0]==s==saved["surface"][0]
            assert np.array_equal(a,saved["wcoat"][1]) and np.array_equal(b,saved["surface"][1])
        rows.append(run)
        if (i+1)%20==0:
            print("timed",i+1,flush=True)
    totals={}
    for name in fn:
        v=np.asarray([row["ms"][name] for row in rows])
        totals[name]=dict(mean=float(v.mean()),median=float(np.median(v)),p95=float(np.percentile(v,95)),over100=int((v>100).sum()))
    out=dict(rows=rows,ms=totals,gpu=torch.cuda.get_device_name(),peak_mib=torch.cuda.max_memory_allocated()/2**20)
    write(target/("timing_after.json" if stats is not None else "timing_before.json"),out)
    print("TIMING",totals,flush=True)


@torch.inference_mode()
def run(target,surface,model):
    recipe=read(surface/"frozen.json")["recipe"]
    templates=normal_prints(DATA)
    if not (target/"timing_before.json").exists():
        timing(target,model,recipe,templates)
    if (target/"fit.json").exists():
        info=read(target/"fit.json")
    else:
        info=fit(model,DATA,target)
    assert info["source"]==digest(target/"calibration.py") and info["sha"]==digest(target/"calibration.pt")
    print("FITTED",info["scales"],info["seconds"],info["bytes"],flush=True)
    stats=torch.load(target/"calibration.pt",weights_only=True,map_location="cuda:0")
    if not (target/"timing_after.json").exists():
        timing(target,model,recipe,templates,stats)
    start=monotonic()
    while not (target/"evaluate").is_file():
        if monotonic()-start>1200:
            raise TimeoutError("Evaluation script not staged")
        sleep(4)
    from calibration_eval import evaluate
    evaluate(target,surface,model,recipe,templates,stats)
