"""Learn a joint normal density of local appearance and position using diagonal mixtures."""
import cv2
import numpy as np
import torch

from density16_features import features

COMPONENTS = 48
STEPS = 16
FLOOR = (.14,.24,.24,.24,.32,.42,.17,.17,.18,.20,.17,.17)
METHODS = ("base","appearance","spatial","detail","soft","relative")


def log_components(x,model,cols=slice(None)):
    # Drop constants independent of x. Clipping variance protects flat surfaces.
    center,var,mass = model
    center,var,x = center[:,cols],var[:,cols],x[:,cols]
    inv = var.reciprocal()
    bias = mass.log()-.5*(var.log()+center.square()*inv).sum(1)
    return (x@(center*inv).T-.5*(x.square()@inv.T))+bias


def fit(x,seed,k=COMPONENTS,steps=STEPS):
    """EM on normal train/good only. No query heatmap, image label or mask is used."""
    assert x.ndim==2 and x.shape[1]==12 and len(x)>=k
    rng = torch.Generator(device="cpu").manual_seed(seed)
    idx = torch.randperm(len(x),generator=rng)[:k].to(x.device)
    minimum = x.new_tensor(FLOOR).square()
    center = x[idx]
    var = torch.maximum(x.var(0,unbiased=False)*.3,minimum).expand_as(center)
    mass = x.new_full((k,),1./k)
    x2 = x.square()
    for _ in range(steps):
        logits = log_components(x,(center,var,mass))
        p = logits.softmax(1)
        count = p.sum(0).clamp_min(1e-6)
        center = (p.T@x)/count[:,None]
        var = torch.maximum((p.T@x2)/count[:,None]-center.square(),minimum)
        mass = (count+1)/(count.sum()+k)
    return center,var,mass


def energies(x,model):
    """Three normal likelihoods, marginal, conditional on position, and conditional detail."""
    def logprob(cols):
        return torch.logsumexp(log_components(x,model,cols),1)
    appearance = logprob(slice(0,10))
    pos = logprob(slice(10,12))
    context = logprob([0,1,2,8,9,10,11])
    joint = logprob(slice(None))
    return torch.stack((-appearance,pos-joint,context-joint),1)


def calibrate(x,model):
    e = energies(x,model)
    return torch.quantile(e,e.new_tensor([.50,.97,.995]),dim=0)


def evidence(rgb,params):
    """Compute three bounded per-pixel anomaly fields on the fixed 512-pixel grid."""
    center,var,mass,quantiles = params
    x = torch.from_numpy(features(rgb).reshape(-1,12)).to(center.device)
    e = torch.cat([energies(chunk,(center,var,mass)) for chunk in x.split(65536)])
    median,upper,_ = quantiles
    scale = (upper-median).clamp_min(4.)
    z = (e-median)/scale
    # Saturate extreme distances so one noisy channel cannot dominate the base detector.
    field = torch.tanh((z-.65)*.95)
    out = field.reshape(*rgb.shape[:2],3).cpu().numpy()
    return cv2.GaussianBlur(out,(0,0),.8)


def combine(heat,signals,method):
    if method=="base":
        return heat
    if method not in METHODS:
        raise ValueError(method)
    a,s,d = cv2.split(signals)
    if method=="relative":
        # Contrast the query with its own broad vicinity to avoid shifting a whole image.
        delta = .30*(s-cv2.blur(s,(47,47))).clip(-1.,1.)
    elif method=="soft":
        delta = .12*s
    else:
        delta = .30*{"appearance":a,"spatial":s,"detail":d}[method]
    # The same constant factor for every query keeps the output bounded.
    return heat*cv2.resize(np.exp(delta-.30),heat.shape[1::-1])


def apply(heat,rgb,route,bank,method):
    if method=="base":
        return heat
    if route not in bank:
        return heat*np.float32(np.exp(-.30))
    return combine(heat,evidence(rgb,bank[route]),method)


@torch.inference_mode()
def predict(model,image,recipe,templates,bank,method):
    from integrated12 import predict as original
    score,route,_,raw = original(model,image,recipe,templates,compare=True)
    h,w = raw.shape
    ratio = 512/max(h,w)
    rgb = cv2.resize(np.asarray(image.convert("RGB")),(round(w*ratio),round(h*ratio)),interpolation=cv2.INTER_AREA)
    return score,apply(raw,rgb,route,bank,method)
