"""Recover faint short ceramic cracks by connecting nearby fragments across weak dark pixels."""
import cv2
import numpy as np

import shortcrack
import structure_refine as structure
from shortcrack_filter import shape_weights


def has_fragment_pair(strong):
    """Require two individually subthreshold fragments close enough to share a gap."""
    _, parts, sizes, _ = cv2.connectedComponentsWithStats(strong.astype("u1"), connectivity=8)
    major = np.flatnonzero(sizes[1:, cv2.CC_STAT_AREA] >= 5) + 1
    if len(major) != 2:
        return False
    areas = sizes[major, cv2.CC_STAT_AREA]
    if areas.max() >= 24 or areas.sum() < 24:
        return False
    reach = cv2.dilate((parts == major[0]).astype("u1"), np.ones((7,7), "u1"))
    return bool(reach[parts == major[1]].any())


def connected_traces(gray):
    """Link adjacent strong components only when a weaker dark path spans the gap."""
    smooth = cv2.GaussianBlur(gray, (3, 3), .65)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    dark = cv2.morphologyEx(smooth, cv2.MORPH_BLACKHAT, kernel)
    _, labels, stats, _ = cv2.connectedComponentsWithStats((dark >= 5).astype("u1"), connectivity=8)
    traces = np.zeros_like(gray, dtype=np.float32)
    for index in np.flatnonzero(stats[:, cv2.CC_STAT_AREA] >= 24):
        if index == 0:
            continue
        x, y, width, height, area = map(int, stats[index])
        if not 10 <= max(width, height) <= 54:
            continue
        window = np.s_[y:y+height, x:x+width]
        region = labels[window] == index
        strong = region & (dark[window] >= 6)
        if strong.sum() < .5 * area or not has_fragment_pair(strong):
            continue
        points = cv2.findNonZero(region.astype("u1"))
        length = 1. + max(cv2.minAreaRect(points)[1])
        if not 14 <= length <= 54 or area > min(.25*length**2, 5*length):
            continue
        around = gray[max(0,y-8):y+height+8, max(0,x-8):x+width+8]
        if around.std() > 12 or around.mean() < 40:
            continue
        traces[window][region] = dark[window][region]
    return traces


def bridge_grid(field, rgb, *, compare=False):
    """Apply a spatially restricted addition to the original short-crack response."""
    old = shortcrack.protect_grid(field, rgb)
    def unchanged():
        return (old, old, old) if compare else old

    if structure.crack(field).max() >= shortcrack.LONG_PEAK:
        return unchanged()
    height, width = field.shape
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.resize(gray, (width*3, height*3), interpolation=cv2.INTER_AREA)
    traces = connected_traces(gray)
    if not traces.any():
        return unchanged()
    # Apply the previous study's full-confidence bend criterion only to new bridges.
    reliable = shape_weights(traces, length=False) == 1.
    if not compare and not np.any(reliable & (traces > 0)):
        return old
    result = merge_support(field, old, traces * reliable)
    if compare:
        return old, merge_support(field, old, traces), result
    return result


def merge_support(field, old, traces):
    height, width = field.shape
    # Very narrow fragments can cover less than half a cell. Pool only on their support.
    blocks = traces.reshape(height, 3, width, 3)
    peak = blocks.max(axis=(1,3))
    mean = blocks.mean(axis=(1,3))
    support = np.sqrt(np.minimum(1., (.5*peak + .5*mean) / 7.))
    # Retain the frozen short branch's response scale and semantic evidence cap.
    candidate = .10 * np.minimum(field / .07, 1.) * support
    result = np.maximum(old, candidate)
    return result


def predict(model, image, recipe, templates):
    """Use the existing retrieval route and full-resolution map from frozen inference."""
    score, group, maps = shortcrack.predict(model, image, recipe, templates, compare=True)
    if group != structure.CERAMIC:
        return score, maps["protected"]
    size = image.size
    field = structure.restore(maps["raw"].astype("f",copy=False), structure.grid(size))
    return score, structure.restore(bridge_grid(field, np.asarray(image.convert("RGB"))), size)
