"""One shared correction for every product. No ground-truth data enters predict()."""
import cv2
import numpy as np
import torch
from stable_maps import raw_predictions,generate
from focus_maps import signals,combine
from surface_maps import updated

BASE="previous"
OPTIONS=("guided","context","reference","scales","combined")
ALL=(BASE,*OPTIONS)


def box(x,r):
    return cv2.blur(x,(2*r+1,2*r+1),borderType=cv2.BORDER_REFLECT_101)


def guidance(image,logmap,r):
    """Local linear regression on RGB. Keep the aligned component, not the intercept."""
    pixels=image.astype(np.float32)
    center=pixels-box(pixels,r)
    mean=box(pixels,r)
    cov=box(pixels*logmap[...,None],r)-mean*box(logmap,r)[...,None]
    spread=np.maximum(box(pixels*pixels,r)-mean**2,0)
    # Average coefficients across adjacent windows to avoid rings on flat textures.
    coef=box(cov/(spread+100),r)
    return np.mean(coef*center,axis=2)


def reference_map(image,templates):
    """High-frequency colour and texture departures calibrated by retrieved normals."""
    def features(im):
        x=im.astype(np.float32)
        band=x-box(x,6)
        return np.sqrt(box(np.mean(band*band,axis=2),2).clip(0,None))
    old=np.stack([features(cv2.resize(t,image.shape[1::-1]) if t.shape!=image.shape else t)
                  for t in templates])
    energy=features(image)
    scale=old.std(0)+.25*old.mean(0)+3
    diff=np.abs(energy-old.mean(0))/scale
    return np.log1p(cv2.GaussianBlur(diff,(0,0),1.1).clip(0,6))


def modifiers(heat,image,normals,coarse,tile,wanted):
    """All coefficients and operations are identical across the full image stream."""
    size=image.shape[1::-1]
    m=cv2.resize(heat,size,interpolation=cv2.INTER_LINEAR)
    score=np.log(m+.0001)
    if "guided" in wanted or "combined" in wanted:
        edge=(.6*guidance(image,score,6)+.65*guidance(image,score,14)).clip(-.52,.52)
        if "guided" in wanted:
            yield "guided",edge
    if "context" in wanted or "combined" in wanted:
        # Normalize the slow variation of the background using two window sizes.
        background=.5*box(m,17)+.5*box(m,46)
        contrast=np.log((m+.001)/(background+.001))
        local=(.38*contrast).clip(-.65,.55)
        if "context" in wanted:
            yield "context",local
    if "reference" in wanted or "combined" in wanted:
        ref=reference_map(image,normals)
        residual=(.42*(ref-ref.mean())).clip(-.4,.6)
        if "reference" in wanted:
            yield "reference",residual
    if "scales" in wanted or "combined" in wanted:
        # Cross-scale consensus between the coarse and four overlapping tile grids.
        joint=np.sqrt(cv2.resize(coarse,size).clip(0,1)*cv2.resize(tile,size).clip(0,1))
        ratio=np.log((joint+.002)/(box(joint,28)+.002))
        agreement=(.42*ratio).clip(-.48,.58)
        if "scales" in wanted:
            yield "scales",agreement
    if "combined" in wanted:
        yield "combined",(.65*edge+.30*local+.55*residual+.50*agreement).clip(-.78,.78)


def apply(heat,delta):
    # A constant multiplier is shared by all images, keeping scores bounded.
    return (heat*cv2.resize(np.exp(delta-.8),heat.shape[1::-1])).clip(0,1)


def evaluate_image(model,image,recipe,templates,wanted):
    parts=raw_predictions(model,image)
    # Only the previous pipeline has product-specific processing.
    key,first,second=recipe.get(parts[1],["baseline","keep","keep"])
    keys={key}
    if {"scales","combined"}.intersection(wanted):
        keys.add("tiles")
    old=dict(generate(model,parts,keys))
    field=old[key]
    if first!="keep":
        assert second=="keep"
        evidence=signals(parts[1],parts[3],templates)
        field=next(v for k,v in combine(field,evidence) if k==first)
    original=updated(parts,field,second)
    def maps():
        if BASE in wanted:
            yield BASE,original
        for name,delta in modifiers(original,parts[5],parts[6],parts[4],old.get("tiles"),wanted):
            yield name,apply(original,delta)
    return parts[0],parts[1],maps()


@torch.inference_mode()
def predict(model,image,plan,templates):
    """Predict one RGB image using only the locked, single global choice."""
    method=plan["selected"]
    assert method in ALL
    score,_,fields=evaluate_image(model,image,plan["recipe"],templates,{method})
    return score,dict(fields)[method]
