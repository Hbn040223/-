"""Reduce score drift for small regions and preserve the strongest responses."""
import cv2
import numpy as np
from guard14 import guarded,grid,appearance_vote

OPTIONS = ("mild","midrange")


def correct(heat,low,vote,method):
    if method=="mild":
        # 40% of the change, in units where a zero vote leaves the score intact.
        balanced = guarded(heat,low,vote,"balanced")
        return np.float32(.6*np.exp(-.45))*heat+.4*balanced
    if method!="midrange":
        raise ValueError(method)
    # Change the transition band. Preserve both the peak core and the quiet background.
    n = max(1,low.size//1000)
    peak = np.partition(low.ravel(),low.size-n)[-n:].mean()
    u = np.minimum(low/max(peak,1e-6),1).astype("f")
    delta = vote*(4*u*(1-u))
    return heat*cv2.resize(np.exp(delta-.45),heat.shape[1::-1])


def predict(model,image,recipe,templates,method):
    from integrated12 import predict as original
    score,heat = original(model,image,recipe,templates)
    low = grid(heat)
    rgb = cv2.resize(np.asarray(image.convert("RGB")),low.shape[::-1],interpolation=cv2.INTER_AREA)
    return score,correct(heat,low,appearance_vote(low,rgb),method)
