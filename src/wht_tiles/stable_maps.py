"""Paired wCoat / 55.28% / stability study. All transforms use frozen weights and RGB only."""
import cv2
import numpy as np
import torch
from torch.nn import functional as F
from tiled_match import fuse, match, vote, stitch
from tile_bank import encode_tiles, tile_inputs

# Tiles alone are kept only as a diagnostic and for replaying the old recipe.
OPTIONS=("baseline","gentle","fusion","detail","dark","coarse","support","residual",
         "texture","shade","spark","context","score")
TRIALS=OPTIONS+("tiles",)


def evidence(rgb, normals):
    """Photometric evidence relative to a normal reference envelope with a 2-pixel tolerance."""
    h,w=rgb.shape[:2]
    size=(w,h)
    samples=np.stack([cv2.resize(t,size) if t.shape!=rgb.shape else t for t in normals])
    # Reducing to grayscale also permits the same thresholds on grayscale products.
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY).astype(np.float32)
    refs=np.stack([cv2.cvtColor(t,cv2.COLOR_RGB2GRAY) for t in samples]).astype(np.float32)
    kernel=np.ones((5,5),np.uint8)
    mean=refs.mean(0)
    noise=cv2.GaussianBlur(refs.std(0),(0,0),1.3)+3
    low=cv2.erode(mean,kernel)
    high=cv2.dilate(mean,kernel)
    dark=np.maximum(low-gray,0)/noise
    light=np.maximum(gray-high,0)/noise
    # Compare the local high-pass energy to the retrieved normal templates.
    def band(x):
        return x-cv2.GaussianBlur(x,(0,0),3)
    residual=band(gray)
    spread=np.mean([np.abs(band(t)) for t in refs],axis=0)
    spread=2+cv2.GaussianBlur(spread,(0,0),2.5)
    hsv=np.abs(residual)/spread
    def weight(x):
        x=cv2.GaussianBlur(x,(0,0),.85)
        return .22+.78*x/(1.5+x)
    return dict(residual=weight(dark+light),texture=weight(hsv),
                shade=weight(dark+np.maximum(-residual,0)/spread),
                spark=weight(light+np.maximum(residual,0)/spread))


def raw_predictions(model,image,ops=None):
    """Expose coarse/fine intermediates from e4f4cea without modifying the frozen matcher."""
    import local_match as lm
    pipeline = getattr(ops, 'mode', '') == 'pipeline'
    rgb=np.asarray(image if pipeline and image.mode=='RGB' else image.convert('RGB'))
    size=rgb.shape[1::-1]
    encoder=model.detector.encoder
    ref=model.detector.matcher
    if ops:
        fine_input=ops.pool.submit(lm.prepare_rgb,rgb,lm.FINE_SIDE)
        thumbnail=ops.pool.submit(lm.detail_template,rgb)
    embed=ops.embed if ops else lm.embed
    pixels=lm.prepare_rgb(rgb)
    desc,tokens=embed(encoder,pixels[None])
    sim,ids=(desc@ref.descriptions.T)[0].topk(lm.NEIGHBORS)
    indices=ids.tolist()
    if pipeline:
        from tile_bank import tile_boxes, SIDE
        route = vote([model.groups[i] for i in indices[:6]])
        key = model.recipe.get(route, ['baseline'])[0]
        if key in ('texture','shade','spark','residual','fusion','dark'):
            ops.pending_tiles = [ops.pool.submit(lm.prepare_rgb, rgb[y:Y,x:X], SIDE)
                                 for y,x,Y,X in tile_boxes(*rgb.shape[:2])]
        smooth = ref.contrasts is not None and np.mean([ref.contrasts[i] for i in indices[:6]])<8
        if smooth or key == 'dark':
            ops.pending_small = ops.pool.submit(ops.resize_small, rgb)
    coarse,robust=lm.match_patches(tokens,(pixels.shape[0]//14,pixels.shape[1]//14),
                                   ids,ref.projection,ref.references)
    pixels=fine_input.result() if ops else lm.prepare_rgb(rgb,lm.FINE_SIDE)
    _,tokens=embed(encoder,pixels[None])
    fine,fine_robust=lm.match_patches(tokens,(pixels.shape[0]//14,pixels.shape[1]//14),
                                       ids,ref.fine_projection,ref.fine_references)
    score=(.5*lm.image_score(robust)+.5*lm.image_score(fine_robust)+.2*(1-float(sim[:3].mean())))/1.4
    thumb=thumbnail.result() if ops else lm.detail_template(rgb)
    small=thumb.shape[1::-1]
    normals=[ref.templates[i] for i in indices[:6]]
    local=np.sqrt(cv2.resize(coarse,small)*cv2.resize(fine,small))
    weight=ops.color if ops else lm.color_weight
    local=(local*weight(thumb,normals)).clip(0,1)
    if ref.contrasts is not None and np.mean([ref.contrasts[i] for i in indices[:6]])<8:
        refine=ops.smooth if ops else lm.refine_smooth_surface
        local=refine(rgb,local,normals)
    base=cv2.resize(local,size,interpolation=cv2.INTER_LINEAR)
    group=vote([model.groups[i] for i in indices[:6]])
    return float(np.clip(score,0,1)),group,base,rgb,coarse,thumb,normals,indices


def local_map(model,rgb,ids,ops=None):
    tokens,grid=encode_tiles(model.detector.encoder,ops.tiles(rgb) if ops else tile_inputs(rgb))
    query=F.normalize(tokens.float()@model.projection,dim=-1).half()
    fields=match(query,grid,[model.bank[i] for i in ids],[model.grids[i] for i in ids])
    h,w=rgb.shape[:2]
    scale=min(1.,1536/max(h,w))
    local=stitch(fields.cpu().numpy(),max(1,round(h*scale)),max(1,round(w*scale)))
    return cv2.resize(local,(w,h))


def generate(model,parts,wanted):
    score,_,base,rgb,coarse,thumb,normals,ids=parts
    size=base.shape[::-1]
    if "baseline" in wanted:
        yield "baseline",base
    if "coarse" in wanted:
        yield "coarse",cv2.resize(coarse,size).clip(0,1)
    if "support" in wanted:
        yield "support",np.sqrt(base*cv2.resize(coarse,size).clip(0,1))
    if "score" in wanted:
        yield "score",base*np.float32(score**1.5)
    if not wanted.difference({"baseline","coarse","support","score"}):
        return
    tile=local_map(model,rgb,ids)
    old=wanted.intersection({"fusion","detail","tiles","dark"})
    yield from fuse(base,tile,rgb,old).items()
    if wanted.difference(old|{"baseline","coarse","support","score"}):
        gentle=np.sqrt(base*np.sqrt(base*tile))
        if "gentle" in wanted:
            yield "gentle",gentle
        if "context" in wanted:
            yield "context",gentle*np.float32(score**1.5)
        if wanted.intersection({"residual","texture","shade","spark"}):
            for k,v in evidence(thumb,normals).items():
                if k in wanted:
                    yield k,gentle*cv2.resize(v,size)


@torch.inference_mode()
def predict(model,image,recipe):
    """Standalone image-only prediction after committing a development recipe."""
    parts=raw_predictions(model,image)
    chosen=recipe.get(parts[1],"baseline")
    return parts[0],dict(generate(model,parts,{chosen}))[chosen]
