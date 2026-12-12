"""Self-supervised local perturbation segmentation on normal contrast features only."""
from collections import Counter
import math
from pathlib import Path
from time import perf_counter
import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

SEED=20261213
SIDE=112
BATCH=8
EPOCHS=16
STRENGTH={"A":0.,"B":.38,"C":.75}


def block(a,b):
    return nn.Sequential(nn.Conv2d(a,b,3,padding=1,bias=False),nn.BatchNorm2d(b),nn.SiLU(),
                         nn.Conv2d(b,b,3,padding=1,bias=False),nn.BatchNorm2d(b),nn.SiLU())


class LocalHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.a=block(12,16)
        self.b=block(16,24)
        self.c=block(24,32)
        self.d=block(56,24)
        self.e=block(40,16)
        self.out=nn.Conv2d(16,1,1)

    def forward(self,x):
        def skip(low,high):
            return torch.cat([F.interpolate(low,size=high.shape[-2:],mode="bilinear",align_corners=False),high],1)
        a=self.a(x)
        b=self.b(F.avg_pool2d(a,2,ceil_mode=True))
        c=self.c(F.avg_pool2d(b,2,ceil_mode=True))
        return self.out(self.e(skip(self.d(skip(c,b)),a)))


def gray(x):
    return cv2.cvtColor(x,cv2.COLOR_RGB2GRAY).astype(np.float32)


def blur(x,sigma):
    return cv2.GaussianBlur(x,(0,0),sigma)


def perturbation(rng,shape):
    """Bounded smooth random fields on residual channels. No defect images or labels."""
    h,w=shape
    if rng.random()<.20:
        zero=np.zeros(shape,np.float32)
        return zero,zero
    n=int(rng.integers(3,16))
    field=cv2.resize(rng.standard_normal((n,n)).astype("f"),(w,h),interpolation=cv2.INTER_CUBIC)
    threshold=np.quantile(field,rng.uniform(.84,.985))
    mask=(field>=threshold).astype("f")
    soft=blur(mask,rng.uniform(.45,2.2))
    sign=rng.choice([-1,1])
    gain=sign*np.exp(rng.uniform(math.log(10),math.log(110)))
    modulation=rng.uniform(0.,.4)*rng.standard_normal(shape).astype("f")
    return (soft*gain*(1+modulation)).astype("f"),mask


def features(stack,noise=None):
    """Query and five to six independent normal neighbours, first row is the query."""
    q=stack[0]
    refs=stack[1:]
    mean=refs.mean(0)
    spread=refs.std(0)+5.
    delta=q-mean
    if noise is not None:
        delta=delta+noise
    fields=[np.arcsinh(delta/spread),np.arcsinh(delta/20.),np.log(spread/8.)]
    for sigma in (1.,3.,9.):
        # Use the linearity of bandpass filters to perturb features, keeping RGB immutable.
        band=delta-blur(delta,sigma)
        high=mean-blur(mean,sigma)
        variation=np.mean([np.abs(r-blur(r,sigma)) for r in refs],0)
        scale=blur(variation,1.5)+2.
        fields.extend([np.arcsinh(band/scale),np.arcsinh((band+high)/scale),np.log(scale/4.)])
    return np.stack(fields).astype("f")


def unique_indices(groups,hashes):
    seen={}
    for i,(g,h) in enumerate(zip(groups,hashes,strict=True)):
        seen.setdefault((g,h),i)
    return list(seen.values())


def training_neighbors(groups,similarity,hashes):
    result=[]
    distinct=unique_indices(groups,hashes)
    for i,g in enumerate(groups):
        valid=[j for j in distinct if groups[j]==g and hashes[i]!=hashes[j]]
        if not valid:
            raise ValueError("No independent reference for "+g)
        result.append(sorted(valid,key=lambda j:-similarity[i,j])[:6])
    return result


def make_crop(images,index,neighbors,rng):
    q=images[index]
    h,w=q.shape
    y=int(rng.integers(max(1,h-SIDE+1)))
    x=int(rng.integers(max(1,w-SIDE+1)))
    def crop(i):
        a=images[i]
        if a.shape!=q.shape:
            a=cv2.resize(a,(w,h))
        a=a[y:y+SIDE,x:x+SIDE]
        if a.shape!=(SIDE,SIDE):
            a=cv2.copyMakeBorder(a,0,SIDE-len(a),0,SIDE-a.shape[1],cv2.BORDER_REFLECT_101)
        return a
    stack=np.stack([crop(i) for i in [index,*neighbors[index]]])
    change,mask=perturbation(rng,(SIDE,SIDE))
    return features(stack,change),mask[None]


def objective(logits,mask):
    p=logits.sigmoid()
    # Mild focal weighting plus soft Dice. Normal crops contribute negative focal loss.
    factor=torch.where(mask>0,(1-p).square()*3,p.square())
    focal=(F.binary_cross_entropy_with_logits(logits,mask,reduction="none")*factor).mean()
    dice=1-(2*(p*mask).sum()+1)/(p.sum()+mask.sum()+1)
    return focal+.2*dice


def fit(target,model):
    from tile_bank import read,write,digest,template_id
    start=perf_counter()
    order=read(Path("references.json"))
    matcher=model.detector.matcher
    assert len(order)==len(matcher.templates)==664
    assert all(Path(path).parts[1:3]==("train","good") for path in order)
    assert [Path(path).parts[0] for path in order]==model.groups and len(set(model.groups))==30
    hashes=[template_id(t) for t in matcher.templates]
    distinct=unique_indices(model.groups,hashes)
    assert len(distinct)==len(set(order))==652
    print("training references",len(distinct),"of",len(order),flush=True)
    sim=(matcher.descriptions@matcher.descriptions.T).cpu().numpy()
    neighbors=training_neighbors(model.groups,sim,hashes)
    images=[gray(t) for t in matcher.templates]
    rng=np.random.default_rng(SEED)
    torch.manual_seed(SEED)
    head=LocalHead().cuda().train()
    opt=torch.optim.AdamW(head.parameters(),lr=.002,weight_decay=.001)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS,eta_min=.00012)
    curve=[]
    for epoch in range(EPOCHS):
        indices=rng.permutation(distinct)
        totals=[]
        for step in range(0,len(indices),BATCH):
            pairs=[make_crop(images,i,neighbors,rng) for i in indices[step:step+BATCH]]
            x,y=[torch.from_numpy(np.stack(a)).cuda() for a in zip(*pairs)]
            opt.zero_grad(set_to_none=True)
            logits=head(x)
            loss=objective(logits,y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(),2.)
            opt.step()
            totals.append(torch.stack([loss.detach(),y.mean()]))
        schedule.step()
        loss,positive=torch.stack(totals).mean(0).tolist()
        assert math.isfinite(loss)
        curve.append(dict(epoch=epoch+1,loss=loss,positive=positive))
        print("fit",epoch+1,"of",EPOCHS,round(loss,5),round(perf_counter()-start,1),flush=True)
    head.eval()
    tmp=target/"synthetic.tmp"
    torch.save(head.state_dict(),tmp)
    dest=target/"synthetic.pt"
    tmp.replace(dest)
    meta=dict(sha=digest(dest),source=digest(target/"synthetic.py"),order=digest(Path("references.json")),
              seed=SEED,side=SIDE,batch=BATCH,epochs=EPOCHS,curve=curve,seconds=perf_counter()-start,
              parameters=sum(p.numel() for p in head.parameters()),bytes=dest.stat().st_size,
              references=dict(Counter(model.groups)),unique=dict(Counter(model.groups[i] for i in distinct)),
              strength=STRENGTH)
    write(target/"fit.json",meta)
    return meta


@torch.inference_mode()
def local_probability(head,thumb,normals):
    h,w=thumb.shape[:2]
    def align(t):
        return gray(t if t.shape==thumb.shape else cv2.resize(t,(w,h)))
    stack=np.stack([gray(thumb),*[align(t) for t in normals]])
    x=torch.from_numpy(features(stack)[None]).to(next(head.parameters()).device)
    return blur(head(x)[0,0].sigmoid().cpu().numpy(),.85)


def fuse(base,probability,mode):
    if mode=="A":
        return base
    alpha=STRENGTH[mode]
    return base*((1-alpha)+alpha*probability)
