"""Reduce the influence of normal density when it disagrees with the original heatmap."""
import cv2
import numpy as np
import torch
from conserve14 import correct,appearance_vote
from density16 import evidence
from refine14 import grid

EXTRA = ("gentle","agreement","boundary","joint")


def strength(low,appearance):
    # Measure overlap with the upper 0.3% of the detector response.
    h = low.astype("f")
    count = max(1,h.size*3//1000)
    threshold = np.partition(h.ravel(),h.size-count)[-count]
    # Local averaging avoids letting a single sharp edge set the scale.
    peak = cv2.blur(appearance,(5,5))[h>=threshold].mean()
    contrast = float(peak-appearance.mean())
    return .08+.24*float(np.clip((contrast-.15)/.65,0.,1.))


def combine_extra(raw,signals,low,vote,method):
    if method not in EXTRA:
        raise ValueError(method)
    a = signals[:,:,0]
    scale = .14 if method in ("gentle","boundary") else strength(low,a)
    base = correct(raw,low,vote,"mild") if method in ("boundary","joint") else raw
    # Keep normalization constant across images, including those with weak agreement.
    return base*cv2.resize(np.exp(a*scale-.32),raw.shape[1::-1])


@torch.inference_mode()
def predict(model,image,recipe,templates,bank,method):
    from integrated12 import predict as original
    score,route,_,raw = original(model,image,recipe,templates,compare=True)
    low = grid(raw)
    rgb = cv2.resize(np.asarray(image.convert("RGB")),low.shape[1::-1],interpolation=cv2.INTER_AREA)
    signals = evidence(rgb,bank[route]) if route in bank else np.zeros((*low.shape,3),"f")
    vote = appearance_vote(low,rgb) if method in ("boundary","joint") else None
    return score,combine_extra(raw,signals,low,vote,method)
