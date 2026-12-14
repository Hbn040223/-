"""Paired full-image patch matching. Reference order and image scores stay frozen."""
import math
import cv2
import numpy as np
import torch
from torch.nn import functional as F

METHODS = ("baseline", "position05", "position0", "self8", "robust")
PRODUCTS = ("wafer2", "iron_lattice", "chip1")


def nearest(features, xy, keys, original_cost, cost):
    """Rescale both spatial terms of the pre-augmented bank, preserving padded keys."""
    ratio = cost / original_cost
    keys = keys.clone()
    keys[..., -4:-2] *= math.sqrt(ratio)
    bias = keys[..., -1]
    bias.masked_fill_(bias < -1, -10)
    bias.copy_(torch.where(bias < -1, bias, bias*ratio))
    query = torch.cat((features, xy*math.sqrt(2*cost), torch.zeros_like(xy[:, :1]),
                       torch.ones_like(xy[:, :1])), dim=1)
    flattened = keys.flatten(0,1).T
    peaks = []
    for chunk in query.split(768):
        dots = chunk @ flattened
        per_reference = dots.view(len(chunk),len(keys),-1).amax(-1)
        peaks.append(per_reference.amax(1))
    distance = 1 + cost*xy.square().sum(1) - torch.cat(peaks)
    return (.5*distance).clamp(0,1)


def repeat_weight(features, grid):
    """Eight distinct 4x4 cells outside the local 5x5 neighborhood must agree."""
    height, width = grid
    x = features.half()
    dots = x @ x.T
    # Suppress nearby patches including the query before pooling across spatial cells.
    ids = torch.arange(len(x),device=x.device)
    delta = torch.arange(-2,3,device=x.device)
    rows = (ids[:,None]//width + delta).clamp(0,height-1)
    cols = (ids[:,None]%width + delta).clamp(0,width-1)
    nearby = (rows[:,:,None]*width + cols[:,None,:]).flatten(1)
    dots.scatter_(1,nearby,-2.)
    cells = F.max_pool2d(dots.view(-1,1,height,width),4,stride=4,ceil_mode=True).flatten(1)
    if cells.shape[1] < 8:
        return torch.ones(len(features),device=features.device)
    eighth = cells.topk(8,dim=1).values[:,-1].float()
    return 1 - .35*((eighth-.85)/.1).clamp(0,1)


def scale_maps(tokens,grid,ids,projection,references):
    import local_match as lm
    assert lm.POSITION_COST == .4
    base,robust = lm.match_patches(tokens,grid,ids,projection,references)
    features = F.normalize(tokens[0] @ projection,dim=-1)
    xy = lm.coordinates(grid,tokens.device)
    keys = references.index_select(0,ids).float()
    relaxed,free,weight = torch.stack([
        nearest(features,xy,keys,lm.POSITION_COST,c) for c in (.05,0.)
    ]+[repeat_weight(features,grid)]).reshape(3,*grid).cpu().numpy()
    return dict(baseline=base,position05=relaxed,position0=free,
                self8=base*weight,robust=robust),float((weight<1).mean())


@torch.inference_mode()
def compare(model,image,recipe):
    """Re-use two encoder passes and the same optional tiled result for all variants."""
    import local_match as lm
    from stable_maps import local_map
    from tiled_match import vote

    rgb = np.asarray(image.convert("RGB"))
    encoder = model.detector.encoder
    ref = model.detector.matcher
    pixels = lm.prepare_rgb(rgb)
    desc,tokens = lm.embed(encoder,pixels[None])
    sim,ids = (desc@ref.descriptions.T)[0].topk(lm.NEIGHBORS)
    indices = ids.tolist()
    route = vote([model.groups[i] for i in indices[:6]])
    key,first,second = recipe[route]
    if key not in ("baseline","fusion") or first!="keep" or second!="keep":
        raise ValueError(f"Unsupported development route {route}")
    coarse,low_rate = scale_maps(tokens,(pixels.shape[0]//14,pixels.shape[1]//14),
                                 ids,ref.projection,ref.references)
    pixels = lm.prepare_rgb(rgb,lm.FINE_SIDE)
    _,tokens = lm.embed(encoder,pixels[None])
    fine,high_rate = scale_maps(tokens,(pixels.shape[0]//14,pixels.shape[1]//14),
                                ids,ref.fine_projection,ref.fine_references)
    score = (.5*lm.image_score(coarse["robust"])+.5*lm.image_score(fine["robust"])
             +.2*(1-float(sim[:3].mean())))/1.4
    thumb = lm.detail_template(rgb)
    size = thumb.shape[1::-1]
    normals = [ref.templates[i] for i in indices[:6]]
    color = lm.color_weight(thumb,normals)
    smooth = ref.contrasts is not None and np.mean([ref.contrasts[i] for i in indices[:6]]) < 8
    tile = local_map(model,rgb,ids) if key=="fusion" else None

    def fields():
        for method in METHODS:
            local = np.sqrt(cv2.resize(coarse[method],size)*cv2.resize(fine[method],size))
            local = (local*color).clip(0,1)
            if smooth:
                local = lm.refine_smooth_surface(rgb,local,normals)
            base = cv2.resize(local,image.size,interpolation=cv2.INTER_LINEAR)
            yield method, base if tile is None else np.sqrt(base*tile)

    return float(np.clip(score,0,1)),route,fields(),[low_rate,high_rate]
