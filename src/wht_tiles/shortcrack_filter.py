"""Attenuate short or nearly straight candidates from ceramic crack protection."""
import cv2
import numpy as np

import shortcrack as previous
import structure_refine as structure

MIN_LENGTH = 14.
FULL_LENGTH = 17.
MIN_BEND = .13
FULL_BEND = .22
MAX_ATTENUATION = .45


def shape_weights(signal, *, length=True, bend=True):
    """Measure each accepted component on the same grid used to detect it."""
    _, labels, stats, _ = cv2.connectedComponentsWithStats(
        (signal > 0).astype(np.uint8), connectivity=8,
    )
    weights = np.ones_like(signal)
    for index, (x, y, width, height, _) in enumerate(stats[1:], start=1):
        window = np.s_[y:y+height, x:x+width]
        pixels = labels[window] == index
        points = cv2.findNonZero(pixels.astype(np.uint8))
        extent = 1. + max(cv2.minAreaRect(points)[1])
        _, _, variances = cv2.PCACompute2(points.reshape(-1,2).astype(np.float32), None)
        deviation = np.sqrt(float(variances[1,0]) / float(variances[0,0]))
        shortness = np.clip((FULL_LENGTH-extent)/(FULL_LENGTH-MIN_LENGTH), 0., 1.) if length else 0.
        straightness = np.clip((FULL_BEND-deviation)/(FULL_BEND-MIN_BEND), 0., 1.) if bend else 0.
        weights[window][pixels] = 1. - MAX_ATTENUATION*max(shortness, straightness)
    return weights


def protect_grid(field, rgb, *, compare=False, length=True, bend=True):
    """Apply the same evidence and long-crack gate, with shape-weighted short responses."""
    axial = structure.crack(field)
    if axial.max() >= previous.LONG_PEAK:
        return (axial, axial, axial) if compare else axial
    height,width = field.shape
    grid = (width,height)
    gray = cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    gray = cv2.resize(gray,tuple(previous.GRID_MULTIPLE*c for c in grid),interpolation=cv2.INTER_AREA)
    signal,strength = previous.component_evidence(gray)
    dark = cv2.resize(signal,grid,interpolation=cv2.INTER_AREA)
    if dark.max()<6:
        return (axial, axial, axial) if compare else axial
    support = np.minimum(field/.07,1.)*np.sqrt(np.minimum(dark/10,1.))
    if support.max()<.5:
        return (axial, axial, axial) if compare else axial

    divisor = np.maximum(dark,1.e-6)
    weights = shape_weights(signal,length=length,bend=bend)
    confidence = cv2.resize(strength*weights,grid,interpolation=cv2.INTER_AREA)/divisor
    filtered = np.maximum(.7*axial,support*confidence)
    if not compare:
        return filtered
    old = np.maximum(.7*axial,support*(cv2.resize(strength,grid,interpolation=cv2.INTER_AREA)/divisor))
    return axial,old,filtered


def predict(model, image, recipe, templates, *, compare=False, length=True, bend=True):
    """Single-image entry sharing the same detector, routes and scores."""
    import torch
    from stable_maps import raw_predictions
    from focus_maps import signals,combine
    from surface_maps import baseline,updated

    with torch.inference_mode():
        parts = raw_predictions(model,image)
        score,group,_,rgb = parts[:4]
        key,first,second = recipe.get(group,["baseline","keep","keep"])
        field = baseline(model,parts,key)
        if first!="keep":
            field = next(value for name,value in combine(field,signals(group,rgb,templates)) if name==first)
        field = updated(parts,field,second)
        if group!=structure.CERAMIC:
            old = structure.refine(group,field,rgb)
            if compare:
                return score,group,dict(raw=field,axial=old,short=old,filtered=old)
            return score,old
        size = field.shape[::-1]
        grid = structure.restore(field.astype(np.float32,copy=False),structure.grid(size))
        result = protect_grid(grid,rgb,compare=compare,length=length,bend=bend)
        if compare:
            maps = {key:structure.restore(value,size)
                    for key,value in zip(("axial","short","filtered"),result,strict=True)}
            return score,group,dict(raw=field,**maps)
        return score,structure.restore(result,size)
