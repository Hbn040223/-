"""Paired clean wCoat and frozen 60.75% results with shared DINOv2 features."""
import cv2
import numpy as np
import torch
from calibration import SCALES,MODES,grids,patch_distances,calibrate
from tiled_match import vote,fuse
from stable_maps import local_map,evidence
from focus_maps import signals,combine
from surface_maps import updated


def both(model,image,recipe,templates,stats,modes=MODES,need_full=True):
    import local_match as lm
    rgb=np.asarray(image.convert("RGB"))
    size=rgb.shape[1::-1]
    encoder=model.detector.encoder
    ref=model.detector.matcher
    fields=[]
    for scale,side,(proj,bank) in zip(SCALES,(lm.GRID_SIDE,lm.FINE_SIDE),grids(model),strict=True):
        pixels=lm.prepare_rgb(rgb,side)
        grid=(pixels.shape[0]//14,pixels.shape[1]//14)
        desc,tokens=lm.embed(encoder,pixels[None])
        if scale=="coarse":
            sim,ids=(desc@ref.descriptions.T)[0].topk(lm.NEIGHBORS)
        raw,cell=patch_distances(tokens,grid,ids,proj,bank)
        variants=calibrate(raw,cell,stats[scale],modes)
        fields.append({k:v.view(2,*grid).cpu().numpy() for k,v in variants.items()})
    indices=ids.tolist()
    group=vote([model.groups[i] for i in indices[:6]])
    thumb=lm.detail_template(rgb)
    small=thumb.shape[1::-1]
    normal=[ref.templates[i] for i in indices[:6]]
    weights=lm.color_weight(thumb,normal)
    smooth=ref.contrasts is not None and np.mean([ref.contrasts[i] for i in indices[:6]])<8
    key,first,second=recipe.get(group,["baseline","keep","keep"]) if need_full else ("baseline","keep","keep")
    tile=local_map(model,rgb,indices) if key not in ("baseline","support") else None
    extra=evidence(thumb,normal)[key] if key in ("residual","texture","shade","spark") else None
    detail=signals(group,rgb,templates) if first!="keep" else {}
    for mode in modes:
        coarse,robust=fields[0][mode]
        fine,fine_robust=fields[1][mode]
        score=(.5*lm.image_score(robust)+.5*lm.image_score(fine_robust)+.2*(1-float(sim[:3].mean())))/1.4
        score=float(np.clip(score,0,1))
        local=np.sqrt(cv2.resize(coarse,small)*cv2.resize(fine,small))
        local=(local*weights).clip(0,1)
        if smooth:
            local=lm.refine_smooth_surface(rgb,local,normal)
        base=cv2.resize(local,size,interpolation=cv2.INTER_LINEAR)
        if key=="baseline":
            out=base
        elif key=="support":
            out=np.sqrt(base*cv2.resize(coarse,size).clip(0,1))
        elif extra is not None:
            out=np.sqrt(base*np.sqrt(base*tile))*cv2.resize(extra,size)
        else:
            out=fuse(base,tile,rgb,{key})[key]
        if first!="keep":
            out=next(m for k,m in combine(out,detail) if k==first)
        if second!="keep":
            out=updated((score,group,base,rgb,coarse,thumb,normal,indices),out,second)
        yield mode,score,base,out,group


@torch.inference_mode()
def predict(model,image,recipe,templates,stats,mode,full):
    _,score,clean,special,_=next(both(model,image,recipe,templates,stats,(mode,),full))
    return score,special if full else clean
