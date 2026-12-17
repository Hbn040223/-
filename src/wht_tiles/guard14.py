"""Two additional checks to limit low-confidence amplification in the appearance vote."""
import cv2
import numpy as np
from refine14 import grid,appearance_vote

GUARDS = ("gated","balanced")


def guarded(heat,low,vote,method):
    if method not in GUARDS:
        raise ValueError(method)
    # Ramp up the adjustment only near the strongest image responses.
    n = max(1,low.size//1000)
    peak = np.partition(low.ravel(),low.size-n)[-n:].mean()
    weight = np.minimum(low/(peak+.002),1).astype("f")
    delta = vote*(weight*weight*(3-2*weight))
    if method=="balanced":
        # Remove any local gain shared by the high-scoring region as a whole.
        w = weight**2
        center = cv2.blur(w*delta,(41,41))/(.01+cv2.blur(w,(41,41)))
        delta = (delta-center*weight).clip(-.45,.45)
    return heat*cv2.resize(np.exp(delta-.45),heat.shape[1::-1])


def predict(model,image,recipe,templates,method):
    from integrated12 import predict as original
    score,heat = original(model,image,recipe,templates)
    low = grid(heat)
    rgb = cv2.resize(np.asarray(image.convert("RGB")),low.shape[::-1],interpolation=cv2.INTER_AREA)
    return score,guarded(heat,low,appearance_vote(low,rgb),method)
