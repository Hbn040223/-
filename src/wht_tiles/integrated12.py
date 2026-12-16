"""Single-image localization with four frozen, retrieval-selected refinements."""
import cv2
import numpy as np
import torch
from skimage.transform import resize
from structure_refine import PRODUCTS,restore
from shortcrack import refine
from match8_local import axial_response,localize

WAFER = "wafer2"
TARGETS = (*PRODUCTS,WAFER)


def wafer_map(robust,rgb):
    """Preserve the exact native -> 512 -> native path of the wafer comparison."""
    h,w = robust.shape
    shape = (512,max(1,round(w*512/h))) if h>=w else (max(1,round(h*512/w)),512)
    grid = resize(robust.astype(np.float64),shape,order=1,anti_aliasing=False,
                  preserve_range=True).clip(0.,1.).astype("f")
    return restore(localize(WAFER,axial_response(grid),rgb),(w,h))


def refine_route(group,original,rgb,robust=None):
    if group==WAFER:
        if robust is None or robust.shape!=original.shape:
            raise ValueError("Wafer requires aligned robust matches")
        return wafer_map(robust,rgb)
    return refine(group,original,rgb)


def extract(model,image,compare):
    """Use the unchanged image score. Expose robust distances without a second encoding."""
    import local_match as lm
    from tiled_match import vote
    rgb = np.asarray(image.convert("RGB"))
    ref = model.detector.matcher
    encoder = model.detector.encoder
    pixels = lm.prepare_rgb(rgb)
    desc,tokens = lm.embed(encoder,pixels[None])
    sim,ids = (desc@ref.descriptions.T)[0].topk(lm.NEIGHBORS)
    indices = ids.tolist()
    group = vote([model.groups[i] for i in indices[:6]])
    coarse,three = lm.match_patches(tokens,(pixels.shape[0]//14,pixels.shape[1]//14),
                                    ids,ref.projection,ref.references)
    pixels = lm.prepare_rgb(rgb,lm.FINE_SIDE)
    _,tokens = lm.embed(encoder,pixels[None])
    fine,fine_three = lm.match_patches(tokens,(pixels.shape[0]//14,pixels.shape[1]//14),
                                       ids,ref.fine_projection,ref.fine_references)
    score = (.5*lm.image_score(three)+.5*lm.image_score(fine_three)
             +.2*(1-float(sim[:3].mean())))/1.4
    thumb = lm.detail_template(rgb)
    small = thumb.shape[1::-1]
    normals = [ref.templates[i] for i in indices[:6]]
    weight = lm.color_weight(thumb,normals)
    smooth = ref.contrasts is not None and np.mean([ref.contrasts[i] for i in indices[:6]])<8

    def build(a,b):
        local = np.sqrt(cv2.resize(a,small)*cv2.resize(b,small))
        local = (local*weight).clip(0,1)
        if smooth:
            local = lm.refine_smooth_surface(rgb,local,normals)
        return cv2.resize(local,image.size,interpolation=cv2.INTER_LINEAR)

    robust = build(three,fine_three) if group==WAFER else None
    base = build(coarse,fine) if group!=WAFER or compare else robust
    return (float(np.clip(score,0,1)),group,base,rgb,coarse,thumb,normals,indices),robust


@torch.inference_mode()
def predict(model,image,recipe,templates,*,compare=False):
    """Return (image score, full-resolution map). Comparison mode also exposes the original."""
    from surface_maps import baseline,updated
    from focus_maps import signals,combine

    parts,robust = extract(model,image,compare)
    score,group,_,rgb = parts[:4]
    key,first,second = recipe.get(group,("baseline","keep","keep"))
    if group==WAFER and (key,first,second)!=("baseline","keep","keep"):
        raise ValueError("This wafer branch requires the frozen baseline recipe")
    field = baseline(model,parts,key)
    if first!="keep":
        assert second=="keep"
        field = next(v for k,v in combine(field,signals(group,rgb,templates)) if k==first)
    original = updated(parts,field,second)
    final = refine_route(group,original,rgb,robust)
    if compare:
        return score,group,original,final
    return score,final
