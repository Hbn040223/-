"""Image-only extension of wht_vit. No labels or test paths are passed to predict()."""
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from tile_bank import BASE, MODEL_HASH, TAPS, SIDE, DIM, digest, encode_tiles, read, tile_boxes, tile_inputs

METHODS = ("baseline", "tiles", "fusion", "detail", "dark")
CONTROL = "fusion"


class CaptureCoarse:
    """Reuse the exact first forward pass of wCoat's matcher for the shared retrieval."""
    def __init__(self, encoder):
        self.encoder = encoder
        self.descriptor = None

    def __getattr__(self, key):
        return getattr(self.encoder, key)

    def token_layers(self, x, taps):
        result = self.encoder.token_layers(x, taps)
        if self.descriptor is None:
            assert tuple(taps)==(6,9,12)
            mid, deep, last = result
            vec = torch.cat([last[:,0], F.normalize(mid[:,1:].mean(1),dim=-1),
                             F.normalize(deep[:,1:].mean(1),dim=-1)],dim=-1)
            self.descriptor = F.normalize(vec,dim=-1)
        return result


def axis_weights(start, end, total):
    length = end-start
    overlap = 2*length-total
    out = np.ones(length, np.float32)
    if 0 < overlap < length:
        ramp = (np.arange(overlap,dtype=np.float32)+.5)/overlap
        if start:
            out[:overlap]=ramp
        else:
            out[-overlap:]=ramp[::-1]
    return out


def stitch(maps, height, width):
    """Blend in the overlap before restoring the original resolution."""
    canvas=np.zeros((height,width),np.float32)
    total=np.zeros_like(canvas)
    for m,(y,x,Y,X) in zip(maps,tile_boxes(height,width),strict=True):
        w=axis_weights(y,Y,height)[:,None]*axis_weights(x,X,width)
        canvas[y:Y,x:X]+=cv2.resize(m,(X-x,Y-y),interpolation=cv2.INTER_LINEAR)*w
        total[y:Y,x:X]+=w
    return canvas/total


def dark_signal(rgb, small=None):
    scale=1024/max(rgb.shape[:2])
    h,w=[max(1,round(n*scale)) for n in rgb.shape[:2]]
    if small is None:
        small=cv2.resize(rgb,(w,h),interpolation=cv2.INTER_AREA).astype(np.float32)
    gray=-cv2.cvtColor(cv2.GaussianBlur(small,(3,3),.8),cv2.COLOR_RGB2GRAY)
    pad=cv2.copyMakeBorder(gray,8,8,8,8,cv2.BORDER_REPLICATE)
    contrast=np.zeros_like(gray)
    for r in (4,8):
        d=round(r/np.sqrt(2))
        for y,x in ((0,r),(r,0),(d,d),(d,-d)):
            a=pad[8+y:8+y+h,8+x:8+x+w]
            b=pad[8-y:8-y+h,8-x:8-x+w]
            np.maximum(contrast,gray-np.maximum(a,b),out=contrast)
    return cv2.resize(.25+.75*contrast/(contrast+2.1984477043151855),rgb.shape[1::-1])


def fuse(base, tile, rgb, methods):
    result={}
    if "baseline" in methods:
        result["baseline"]=base
    if "tiles" in methods:
        result["tiles"]=tile
    if any(m in methods for m in ("fusion","detail","dark")):
        combined=np.sqrt(base*tile)
        if "fusion" in methods:
            result["fusion"]=combined
        if "detail" in methods:
            bg=cv2.GaussianBlur(cv2.resize(tile,(96,96),interpolation=cv2.INTER_AREA),(0,0),5)
            rel=tile/(tile+cv2.resize(bg,tile.shape[::-1])+1e-6)
            result["detail"]=combined*rel
        if "dark" in methods:
            result["dark"]=combined*dark_signal(rgb)
    return result


def vote(groups):
    counts=Counter(groups)
    label,n=counts.most_common(1)[0]
    return label if n*2>len(groups) else None


def match(query, grid, bank, grids):
    """Nearest spatially penalized normal patch per reference, then robust top three."""
    from local_match import coordinates
    qxy=coordinates(grid,query.device)
    positions=torch.cat([coordinates(g,query.device) for g in grids])
    # The same corner of each reference is used for each query crop.
    keys=torch.cat(bank,dim=1)
    lengths=[b.shape[1] for b in bank]
    scores=[]
    for q,p in zip(query.split(384,dim=1),qxy.split(384)):
        sim=torch.bmm(q,keys.transpose(1,2)).float()
        cost=.35*(p.square().sum(1,keepdim=True)+positions.square().sum(1)-2*p@positions.T)
        sim.sub_(cost)
        if min(lengths)==max(lengths):
            best=sim.reshape(4,len(p),len(bank),lengths[0]).amax(-1)
        else:
            best=torch.stack([part.amax(-1) for part in sim.split(lengths,dim=-1)],dim=-1)
        top=best.topk(min(3,len(bank)),dim=-1).values
        scores.append((1-.5*(top[:,:,0]+top.mean(-1))).clamp(0,2)*.5)
    return torch.cat(scores,dim=1).reshape(4,*grid)


class TiledMatcher:
    def __init__(self,recipe=None):
        from vit_ad import Detector
        self.detector=Detector(BASE/"model.pt","cuda")
        model=torch.load("tiles.pt",map_location="cpu",weights_only=True,mmap=True)
        meta=model["metadata"]
        assert meta["parent"]==MODEL_HASH and meta["taps"]==list(TAPS) and meta["side"]==SIDE
        assert meta["order"]==digest(Path("references.json")) and meta["dimension"]==DIM
        self.groups=[Path(p).parts[0] for p in read(Path("references.json"))]
        self.bank=[b.cuda() for b in model["bank"]]
        self.grids=model["grids"]
        self.projection=model["projection"].cuda()
        assert len(self.bank)==len(self.grids)==len(self.groups)==len(self.detector.matcher.descriptions)==664
        self.recipe=recipe

    @torch.inference_mode()
    def predict(self,image,controls=False):
        from local_match import NEIGHBORS
        matcher=self.detector.matcher
        encoder=CaptureCoarse(self.detector.encoder)
        score,base=matcher.predict(encoder,image)
        nearest=(encoder.descriptor@matcher.descriptions.T)[0].topk(NEIGHBORS).indices.tolist()
        # Vote on the same six normal examples used by wCoat's color model.
        # A unanimous six-example product would never win a strict 12-way majority.
        group=vote([self.groups[i] for i in nearest[:6]])
        if self.recipe is None:
            methods=set(METHODS)
        else:
            chosen=self.recipe.get(group,"baseline")
            methods={chosen}
            if controls:
                methods.update(("baseline",CONTROL))
            if methods=={"baseline"}:
                return score,base
        rgb=np.asarray(image.convert("RGB"))
        tokens,grid=encode_tiles(self.detector.encoder,tile_inputs(rgb))
        q=F.normalize(tokens.float()@self.projection,dim=-1).half()
        fields=match(q,grid,[self.bank[i] for i in nearest],[self.grids[i] for i in nearest])
        h,w=base.shape
        scale=min(1.0,1536/max(h,w))
        local=stitch(fields.cpu().numpy(),max(1,round(h*scale)),max(1,round(w*scale)))
        tile=cv2.resize(local,(w,h))
        outputs=fuse(base,tile,rgb,methods)
        if self.recipe is None:
            return score,outputs,group
        if controls:
            return score,dict(baseline=base,fusion=outputs[CONTROL],selected=outputs[chosen]),group
        return score,outputs[chosen]
