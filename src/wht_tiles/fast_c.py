"""Selective inference for the frozen 60.753 recipe. No training or label inputs."""
import cv2
import numpy as np
import torch

import focus_maps
import stable_maps
import surface_maps
from tiled_match import dark_signal


def pit(rgb):
    # Only the pit branch of surface_maps.burn is needed by capacitor1.
    y = focus_maps.grey(rgb)
    r, g, b = rgb.astype("f").transpose(2, 0, 1)
    polymer = np.clip((115-y)/50,0,1)*np.clip((b-g+8)/16,0,1)*np.clip((r-g+10)/18,0,1)
    body = focus_maps.blur(polymer,8)
    sy,sx = np.mgrid[-1:1:y.shape[0]*1j,-1:1:y.shape[1]*1j].astype("f")
    weights = body*np.exp(-4*sx*sx-5*sy*sy)
    center = (weights*sy).sum()/max(1,weights.sum())
    stripe = np.exp(-.5*((sy-center)/.128)**2)
    shadow = np.clip((78-y)/52,0,1)
    return stripe*body*(.16+.84*shadow)


def selective_evidence(rgb, normals, key):
    size = rgb.shape[1::-1]
    gray = focus_maps.grey(rgb)
    refs = np.stack([focus_maps.grey(cv2.resize(t,size) if t.shape!=rgb.shape else t)
                     for t in normals])
    if key in ("texture","shade","spark"):
        def band(x):
            return x-cv2.GaussianBlur(x,(0,0),3)
        spread = np.mean([np.abs(band(t)) for t in refs],axis=0)
        spread = 2+cv2.GaussianBlur(spread,(0,0),2.5)
    if key=="texture":
        value = np.abs(band(gray))/spread
    else:
        mean = refs.mean(0)
        noise = cv2.GaussianBlur(refs.std(0),(0,0),1.3)+3
        kernel = np.ones((5,5),np.uint8)
        dark = np.maximum(cv2.erode(mean,kernel)-gray,0)/noise
        light = np.maximum(gray-cv2.dilate(mean,kernel),0)/noise
        if key=="residual":
            value = dark+light
        elif key in ("shade","spark"):
            residual = band(gray)
            value = dark+np.maximum(-residual,0)/spread if key=="shade" else light+np.maximum(residual,0)/spread
        else:
            raise ValueError(key)
    value = cv2.GaussianBlur(value,(0,0),.85)
    return .22+.78*value/(1.5+value)


def primary(model, parts, key, ops=None):
    # Only local_map output is used as scratch. Neither the input nor templates are changed.
    _,_,base,rgb,_,thumb,normals,ids = parts
    if key not in ("texture","shade","spark","residual","fusion","dark"):
        return surface_maps.baseline(model,parts,key)
    signal = None
    if getattr(ops, 'mode', '') == 'pipeline':
        if key == 'dark':
            signal = ops.pool.submit(dark_signal, rgb, ops.pending_small.result())
        elif key != 'fusion':
            signal = ops.pool.submit(selective_evidence, thumb, normals, key)
    tile = stable_maps.local_map(model,rgb,ids,ops) if ops else stable_maps.local_map(model,rgb,ids)
    np.multiply(base,tile,out=tile)
    np.sqrt(tile,out=tile)
    if key=="fusion":
        return tile
    if key=="dark":
        tile *= signal.result() if signal else dark_signal(rgb,ops.small if ops else None)
        return tile
    np.multiply(base,tile,out=tile)
    np.sqrt(tile,out=tile)
    weight = signal.result() if signal else selective_evidence(thumb,normals,key)
    tile *= cv2.resize(weight,base.shape[::-1])
    return tile


def selected(base, values, method):
    name, power = method.rsplit("_",1)
    ev = values[name].astype("f").clip(0,1)
    if power=="soft":
        return base*np.sqrt(.03+.97*ev)
    if power=="joint":
        return np.sqrt(base*ev)
    return next(m for k,m in focus_maps.combine(base,values) if k==method)


@torch.inference_mode()
def predict(model,image,recipe,templates,ops=None):
    parts = stable_maps.raw_predictions(model,image,ops) if ops else stable_maps.raw_predictions(model,image)
    key, first, second = recipe.get(parts[1],["baseline","keep","keep"])
    field = primary(model,parts,key,ops)
    if first!="keep":
        if second!="keep":
            raise ValueError("Conflicting refinements")
        if ops and first=="axis_joint" and parts[1]==focus_maps.LABEL:
            values=focus_maps.missing(parts[3],templates,axis_only=True,pool=ops.pool)
        elif ops and first=="valley_soft" and parts[1]==focus_maps.BOTTLE:
            values=focus_maps.particle(parts[3],valley_only=True)
        else:
            values=focus_maps.signals(parts[1],parts[3],templates)
        field = selected(field,values,first)
    elif second!="keep":
        if parts[1]=="capacitor1" and second=="pit_soft":
            field = selected(field,{"pit":pit(parts[3])},second)
        else:
            field = surface_maps.updated(parts,field,second)
    return parts[0],field
