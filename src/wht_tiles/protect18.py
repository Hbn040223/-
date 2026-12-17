"""Protect narrow heatmap peaks and cap corrections on unreliable retrieved routes."""
import cv2
import numpy as np
import torch
from agreement16 import grid,evidence,appearance_vote,combine_extra
from diagnose18 import shape_stats

METHODS = ("joint","compact","guard","adaptive","background","coherent")
NORMALIZER = np.float32(np.exp(-.45-.32))


def risk(record):
    """Fixed validation checks for choosing between two frozen detectors."""
    a,b = (record["metrics"][m] for m in ("base","joint"))
    n,p = (record["counts"][m]["70"]["normal"] for m in ("base","joint"))
    reasons = []
    if a["pixel_aupro"]-b["pixel_aupro"]>.02:
        reasons.append("coverage")
    if p>=2*n and p-n>=20:
        reasons.append("normal_fp")
    if all(a[k]-b[k]>.005 for k in ("pixel_ap","pixel_f1")):
        reasons.append("both_down")
    return reasons


def retention(low,rgb):
    # Evidence covering under 0.1% of the image may be a tiny point or a thin line.
    # Return gradually to joint as either the peak area or local support increases.
    area,support,_ = shape_stats(low,rgb)
    return float(np.clip(max((area-.001)/.002,(support-.45)/.30),0.,1.))


def maps(raw,rgb,route,bank,protected,methods=METHODS):
    """Paired or single inference. The category vote comes only from the reference bank."""
    if not set(methods).issubset(METHODS):
        raise ValueError(methods)
    blocked = route in protected or route not in bank
    if blocked and not set(methods).intersection(("joint","compact")):
        return {m:raw for m in methods}
    low = grid(raw)
    signals = evidence(rgb,bank[route]) if route in bank else np.zeros((*low.shape,3),"f")
    full = combine_extra(raw,signals,low,appearance_vote(low,rgb),"joint")
    outputs = {}
    retain = retention(low,rgb)
    for m in methods:
        if m=="joint":
            out = full
        elif m!="compact" and blocked:
            # Route decisions do not change across images of the same retrieved route.
            out = raw
        elif m=="guard":
            out = full
        elif m in ("compact","adaptive"):
            # One common scale within a route so protected peaks cannot jump in rank
            # just because their branch did not include the original unit conversions.
            out = full if retain==1 else retain*full+(1-retain)*NORMALIZER*raw
        elif m=="background":
            background = float(np.median(low[::3,::3]))
            factor = (.005/(.005+background))**.28
            out = full*np.float32(factor)
        elif m=="coherent":
            # Prefer peaks supported by adjacent pixels at two different scales.
            x = low.astype("f")
            support = (.6*cv2.blur(x,(5,5))+.4*cv2.blur(x,(15,15))+.002)/(x+.002)
            factor = np.minimum(support,1.)**.35
            out = full*cv2.resize(factor,raw.shape[1::-1])
        outputs[m] = out
    return outputs


@torch.inference_mode()
def predict(model,image,recipe,templates,bank,protected,method):
    from integrated12 import predict as original
    score,route,_,raw = original(model,image,recipe,templates,compare=True)
    h,w = raw.shape
    scale = 512/max(h,w)
    rgb = cv2.resize(np.asarray(image.convert("RGB")),(round(w*scale),round(h*scale)),interpolation=cv2.INTER_AREA)
    return score,maps(raw,rgb,route,bank,protected,(method,))[method]
