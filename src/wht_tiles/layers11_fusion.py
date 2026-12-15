"""Separate block 6 and block 9+12 distances, with shared weights across products."""
import cv2
import numpy as np

METHODS = ("A","B1","B2","C1","C2","C3")


def fuse_layers(semantic,detail,ratio,fine):
    """Operate on the patch grid. C3 injects the C2 residual at fine scale only."""
    if ratio<=0 or semantic.shape!=detail.shape:
        raise ValueError("Invalid layer scaling or alignment")
    x = semantic
    y = np.clip(detail*ratio,0.,1.)
    eps = np.float32(1e-6)
    # Trust a simple mixture where both layers agree, retreat to x on disagreements.
    trust = (2*np.minimum(x,y)/(x+y+eps))**2
    consensus = x+.5*trust*(y-x)

    # Compare spatial contrasts rather than assuming all products share one texture level.
    def background(v):
        return cv2.GaussianBlur(v,(0,0),2.0,borderType=cv2.BORDER_REFLECT)
    bx,by = background(x),background(y)
    anchor = .15*float(np.mean(x))+eps
    adjustment = ((bx+anchor)/(by+anchor)).clip(.4,2.5)
    aligned = (y*adjustment).clip(0.,1.)
    support = (x/(bx+anchor)).clip(0.,1.)
    contrast = (np.abs(aligned-bx)/(bx+anchor)).clip(0.,1.)
    weight = .5*support*contrast
    adaptive = x+weight*(aligned-x)
    maps = np.stack((x,y,.5*(x+y),consensus,adaptive,adaptive if fine else x))
    return maps,[float(.5*trust.mean()),float(weight.mean()),float((aligned>x).mean()),
                 float(x.mean()),float(y.mean())]
