"""Structure-aware refinement for three retrieved products. No learned mask or label input."""
import cv2
import numpy as np

BOTTLE="infusion_bottle_bottom5"
CERAMIC="ceramic_wafer"
FILTER="air_conditioner_filter"
PRODUCTS=(BOTTLE,CERAMIC,FILTER)


def blur(x,sigma):
    return cv2.GaussianBlur(x,(0,0),sigma)


def grid(size):
    w,h=size
    scale=512/max(h,w)
    return max(1,round(w*scale)),max(1,round(h*scale))


def particle(h):
    """Partly fill holes inside a particle. Discount broad responses around glass rims."""
    low=blur(h,2.)
    closed=cv2.morphologyEx(h,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9)))
    body=blur(.55*h+.45*closed,1.4)
    local=(low+.003)/(low+blur(low,14.)+.006)
    # Dampen between-image baseline drift without forcing every image to have a peak.
    return body*local*np.sqrt(.02/(.006+low.mean()))


def crack(h):
    """Separate persistent axial traces from isolated dark flecks and broad shadows."""
    v=cv2.blur(h,(1,25))
    u=cv2.blur(h,(25,1))
    sharp=np.maximum(v-cv2.blur(v,(7,1)),u-cv2.blur(u,(1,7)))
    return (.25*h+.4*np.maximum(v,u)+.7*np.maximum(sharp,0))/1.35


def bent_fins(h,rgb):
    """Estimate local fin tilt from the structure tensor relative to the rest of the frame."""
    y=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    if y.shape!=h.shape:
        y=cv2.resize(y,h.shape[::-1],interpolation=cv2.INTER_AREA)
    x=cv2.Sobel(y,cv2.CV_32F,1,0,ksize=3,scale=1/8)
    z=cv2.Sobel(y,cv2.CV_32F,0,1,ksize=3,scale=1/8)
    t=blur(x*z,5.)/(blur(x*x,5.)+16.)
    tilt=np.abs(t-np.median(t))
    evidence=blur(np.clip((tilt-.06)/.23,0,1),4.)
    return blur(h*(1+evidence),8.)*.5


def refine_grid(group,h,rgb):
    """Apply to a 512-long-edge heatmap. group is voted by the normal matcher."""
    if group==BOTTLE:
        field=particle(h)
    elif group==CERAMIC:
        field=crack(h)
    elif group==FILTER:
        field=bent_fins(h,rgb)
    else:
        return h
    return np.clip(field,0.,1.).astype(np.float32,copy=False)


def restore(field,size):
    return field if size==field.shape[::-1] else cv2.resize(field,size,interpolation=cv2.INTER_LINEAR)


def refine(group,field,rgb):
    if group not in PRODUCTS:
        return field
    size=field.shape[::-1]
    h=restore(field.astype(np.float32,copy=False),grid(size))
    return restore(refine_grid(group,h,rgb),size)


def predict(model,image,recipe,templates):
    """Inference from one RGB image using the archived detector and training templates."""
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
        return score,refine(group,updated(parts,field,second),rgb)
