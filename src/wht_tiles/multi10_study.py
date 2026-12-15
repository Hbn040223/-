"""Paired development-only run. Decode, GPU matching and CPU refinement overlap."""
from concurrent.futures import ThreadPoolExecutor
from collections import deque,defaultdict
from pathlib import Path
from time import monotonic
import cv2
import numpy as np
import torch

from tile_bank import SPLIT_HASH, PROJECT, DATA, read, write, digest
from stability_study import ev, truth, load_one
from stable_maps import local_map, evidence
from tiled_match import vote, fuse
from focus_maps import normal_prints, combine, signals
from surface_maps import updated
from multi10_distance import distinct, match, METHODS


def features(model,image,uid,tau,recipe):
    import local_match as lm
    rgb = np.asarray(image)
    ref = model.detector.matcher
    encoder = model.detector.encoder
    fields,stats = [],[]
    for j,(side,proj,bank) in enumerate(((lm.GRID_SIDE,ref.projection,ref.references),
                                         (lm.FINE_SIDE,ref.fine_projection,ref.fine_references))):
        pixels = lm.prepare_rgb(rgb,side)
        desc,tokens = lm.embed(encoder,pixels[None])
        if j==0:
            sim,ids = (desc@ref.descriptions.T)[0].topk(lm.NEIGHBORS)
            indices = ids.tolist()
            sims = sim.tolist()
            keep = distinct([uid[k] for k in indices])
        grid = (pixels.shape[0]//14,pixels.shape[1]//14)
        values,info = match(tokens,grid,ids,proj,bank,keep,sims,tau[j])
        fields.append(values)
        stats.append(info)
    route = vote([model.groups[i] for i in indices[:6]])
    plan = recipe.get(route,["baseline","keep","keep"])
    tile = local_map(model,rgb,indices) if plan[0] not in ("baseline","support") else None
    normals = [ref.templates[i] for i in indices[:6]]
    smooth = ref.contrasts is not None and np.mean([ref.contrasts[i] for i in indices[:6]])<8
    score = (.5*lm.image_score(fields[0][-1])+.5*lm.image_score(fields[1][-1])
             +.2*(1-float(sim[:3].mean())))/1.4
    meta = dict(route=route,score=float(np.clip(score,0,1)),stats=stats,unique=len(keep))
    return meta,(rgb,plan,route,fields,tile,normals,smooth,indices)


def refine(parts,templates):
    import local_match as lm
    rgb,(key,first,second),route,fields,tile,normals,smooth,ids = parts
    size = rgb.shape[1::-1]
    thumb = lm.detail_template(rgb)
    small = thumb.shape[1::-1]
    color = lm.color_weight(thumb,normals)
    extra = None
    if key in ("residual","texture","shade","spark"):
        extra = cv2.resize(evidence(thumb,normals)[key],size)
    detail = signals(route,rgb,templates) if first!="keep" else {}
    for i in range(len(METHODS)):
        coarse,fine = fields[0][i],fields[1][i]
        local = np.sqrt(cv2.resize(coarse,small)*cv2.resize(fine,small))
        local = (local*color).clip(0,1)
        if smooth:
            local = lm.refine_smooth_surface(rgb,local,normals)
        base = cv2.resize(local,size,interpolation=cv2.INTER_LINEAR)
        if key=="baseline":
            out = base
        elif key=="support":
            out = np.sqrt(base*cv2.resize(coarse,size).clip(0,1))
        elif extra is not None:
            out = np.sqrt(base*np.sqrt(base*tile))*extra
        else:
            out = fuse(base,tile,rgb,{key})[key]
        if first!="keep":
            out = next(v for k,v in combine(out,detail) if k==first)
        if second!="keep":
            out = updated((None,route,base,rgb,coarse,thumb,normals,ids),out,second)
        yield out


def save(target,index,row,parts,meta,templates):
    rgb = parts[0]
    mask = truth(row,rgb.shape[1::-1])
    maps = []
    for heat in refine(parts,templates):
        assert heat.shape==rgb.shape[:2] and np.isfinite(heat).all() and 0<=heat.min() and heat.max()<=1
        reduced = ev._resize_amap(heat,*mask.shape) if heat.shape!=mask.shape else heat.astype(np.float64)
        maps.append(reduced)
    assert len(maps)==len(METHODS)
    tmp = target/f"{index:04d}.tmp.npz"
    np.savez(tmp,index=index,mask=mask,maps=np.stack(maps),stats=meta["stats"],
             unique=meta["unique"],score=meta["score"],route=str(meta["route"]))
    tmp.replace(target/f"{index:04d}.npz")


def run(target,surface,model,uid,tau):
    split = PROJECT/"项目记录/第二阶段/验证划分.json"
    assert digest(split)==SPLIT_HASH
    data = read(split)
    dev = defaultdict(list)
    for row in data["development"]:
        dev[row["category"]].append(row)
    assert len(dev)==30 and set(dev)==set(model.groups)
    recipe = read(surface/"frozen.json")["recipe"]
    templates = normal_prints(DATA)
    archive = target.parent/"wht_global30_v4"/"development"
    rows,checks = [],[]
    # Run three small smoke-test categories, then start the larger categories early.
    order = sorted(dev,key=lambda k:(len(dev[k]),k))
    for c in order[:3]+order[:2:-1]:
        old = read(archive/(c+".json"))
        assert old["config"]["base"]==digest(surface/"frozen.json") and old["config"]["split"]==SPLIT_HASH
        assert [r["image"] for r in dev[c]]==old["paths"]
        rows.extend(dev[c])
        checks.extend(zip(old["routes"],old["scores"],strict=True))
    paths = [r["image"] for r in rows]
    assert len(paths)==len(set(paths))==len(checks)==1760
    assert set(paths).isdisjoint(r["image"] for r in data["holdout"])
    manifest = dict(paths=paths,split=SPLIT_HASH,recipe=digest(surface/"frozen.json"),
                    methods=list(METHODS),fit=digest(target/"fit.json"),
                    code={k:digest(target/k) for k in ("run_multi10.py","multi10_distance.py","multi10_study.py")})
    if (target/"manifest.json").exists():
        assert read(target/"manifest.json")==manifest
    else:
        write(target/"manifest.json",manifest)
    todo = [i for i in range(len(rows)) if not (target/f"{i:04d}.npz").exists()]
    print("pending",len(todo),flush=True)
    start = monotonic()
    with ThreadPoolExecutor(3) as dec, ThreadPoolExecutor(4) as cpu:
        inputs,outputs = deque(),deque()
        for j,i in enumerate(todo):
            if not j:
                inputs.extend(dec.submit(load_one,rows[k]) for k in todo[:5])
            image = inputs.popleft().result()
            if j+5<len(todo):
                inputs.append(dec.submit(load_one,rows[todo[j+5]]))
            meta,parts = features(model,image,uid,tau,recipe)
            route,score = checks[i]
            assert meta["route"]==route and abs(meta["score"]-score)<1.e-6,(i,route,score,meta)
            outputs.append(cpu.submit(save,target,i,rows[i],parts,meta,templates))
            if len(outputs)>=6:
                outputs.popleft().result()
            if j%25==0 or j==5:
                print("computed",j+1,i,rows[i]["category"],round(monotonic()-start,1),flush=True)
        for job in outputs:
            job.result()
    print("COMPLETE",len(rows),round(monotonic()-start,2),torch.cuda.max_memory_allocated()/2**20,flush=True)
