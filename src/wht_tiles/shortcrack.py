"""Protect short, curved ceramic cracks while preserving the frozen 25-pixel branch."""
import cv2
import numpy as np
import structure_refine as previous

LONG_PEAK = .075
GRID_MULTIPLE = 3


def component_evidence(gray):
    """Find slender dark components at three times the heatmap sampling rate."""
    smooth = cv2.GaussianBlur(gray, (3,3), .65)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13,13))
    dark = cv2.morphologyEx(smooth, cv2.MORPH_BLACKHAT, kernel)
    _, labels, stats, _ = cv2.connectedComponentsWithStats((dark >= 6).astype("u1"), connectivity=8)
    signal = np.zeros_like(gray, dtype=np.float32)
    strength = np.zeros_like(signal)
    for idx in np.flatnonzero(stats[:,cv2.CC_STAT_AREA] >= 24):
        if idx == 0:
            continue
        x,y,w,h,area = map(int,stats[idx])
        if not 10 <= max(w,h) <= 54:
            continue
        pixels = labels[y:y+h,x:x+w] == idx
        pts = cv2.findNonZero(pixels.astype("u1"))
        length = 1. + max(cv2.minAreaRect(pts)[1])
        if not 14 <= length <= 54 or area > min(.25*length**2,5*length):
            continue
        # Reject the ceramic/background step edge, without using fixed image coordinates.
        around = gray[max(0,y-8):y+h+8,max(0,x-8):x+w+8]
        response = dark[y:y+h,x:x+w][pixels]
        if around.std()>12 or around.mean()<40 or response.mean()<7:
            continue
        thin = np.clip((length**2/area-4)/2,0,1)
        contrast = np.clip((response.mean()-7)/1.5,0,1)
        signal[y:y+h,x:x+w][pixels] = response
        strength[y:y+h,x:x+w][pixels] = response*(.05+.05*thin*contrast)
    return signal,strength


def protect_grid(h, rgb, *, return_control=False):
    """Inputs are the pre-structure heatmap and RGB only. Control is for ablation."""
    long_map = previous.crack(h)
    def unchanged():
        return (long_map,long_map) if return_control else long_map

    if long_map.max() >= LONG_PEAK:
        return unchanged()
    height,width = h.shape
    gray = cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    gray = cv2.resize(gray,(GRID_MULTIPLE*width,GRID_MULTIPLE*height),interpolation=cv2.INTER_AREA)
    raw,weighted = component_evidence(gray)
    d = cv2.resize(raw,(width,height),interpolation=cv2.INTER_AREA)
    if d.max() < 6:
        return unchanged()
    support = np.minimum(h/.07,1.)*np.sqrt(np.minimum(d/10,1.))
    if support.max() < .5:
        return unchanged()
    confidence = cv2.resize(weighted,(width,height),interpolation=cv2.INTER_AREA)/np.maximum(d,1.e-6)
    # A confirmed short trace competes with diffuse axial responses within this image.
    final = np.maximum(.7*long_map,support*confidence)
    if return_control:
        return final,np.maximum(long_map,.10*support)
    return final


def refine(group,field,rgb):
    if group != previous.CERAMIC:
        return previous.refine(group,field,rgb)
    size = field.shape[::-1]
    h = previous.restore(field.astype("f",copy=False),previous.grid(size))
    return previous.restore(protect_grid(h,rgb),size)


def predict(model,image,recipe,templates,*,compare=False):
    """Image-only inference. Optional paired outputs share exactly the same frozen features."""
    import torch
    from stable_maps import raw_predictions
    from focus_maps import signals,combine
    from surface_maps import baseline,updated
    with torch.inference_mode():
        parts=raw_predictions(model,image)
        score,group,_,rgb=parts[:4]
        key,first,second=recipe.get(group,["baseline","keep","keep"])
        field=baseline(model,parts,key)
        if first!="keep":
            field=next(m for k,m in combine(field,signals(group,rgb,templates)) if k==first)
        field=updated(parts,field,second)
        if not compare:
            return score,refine(group,field,rgb)
        if group != previous.CERAMIC:
            old=previous.refine(group,field,rgb)
            return score,group,dict(raw=field,long=old,boost=old,protected=old)
        h=previous.restore(field.astype("f",copy=False),previous.grid(image.size))
        result,control=protect_grid(h,rgb,return_control=True)
        return score,group,dict(raw=field,long=previous.refine(group,field,rgb),
                                boost=previous.restore(control,image.size),
                                protected=previous.restore(result,image.size))
