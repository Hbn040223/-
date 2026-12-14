"""A bounded row/column background correction and product-specific local evidence."""
import cv2
import numpy as np


def axial_response(field):
    """Remove diffuse line responses while retaining high-contrast local peaks."""
    # Subsample only along the reduction direction so each score has a matching row/column.
    rows = np.median(field[:,::4],axis=1)[:,None]
    cols = np.median(field[::4,:],axis=0)[None,:]
    floor = np.maximum(rows,cols)
    return (field * (.25 + .75*np.maximum(field-floor,0.)/(field+.002))).astype("f")


def spot_support(gray):
    """Test whether a small dark center is surrounded by a bright interior in all directions."""
    white = cv2.blur((gray>244).astype("f"),(25,25))
    interior = np.clip((white-.55)/.3,0,1)
    dark = np.clip((247.-gray)/95,0,1)
    spot = cv2.GaussianBlur(interior*dark,(0,0),.85)
    return spot


def lattice_support(gray):
    """Compare neighboring periods of a repeated pattern, allowing one pixel of jitter."""
    gray = cv2.GaussianBlur(gray,(3,3),.75)
    contrast = gray-cv2.blur(gray,(15,15))
    errors = []
    for axis in (0,1):
        view = contrast if axis==0 else contrast.T
        shifts = range(7,51)
        costs = [np.abs(view[step::2,::3]-view[:-step:2,::3]).mean() for step in shifts]
        step = shifts[int(np.argmin(costs))]
        if min(costs) >= .9*np.median(costs):
            continue
        padded = cv2.copyMakeBorder(view,step+1,step+1,0,0,cv2.BORDER_REFLECT_101)
        for direction in (-1,1):
            start = step+1+direction*step
            difference = np.minimum.reduce([
                np.abs(view-padded[start+d:start+d+len(view)]) for d in (-1,0,1)])
            errors.append(difference if axis==0 else difference.T)
    if not errors:
        return np.ones_like(gray)
    residual = cv2.GaussianBlur(np.median(np.stack(errors),axis=0),(0,0),1.2)
    return .45+.55*residual/(residual+12)


def localize(product,field,rgb):
    size = field.shape[::-1]
    gray = cv2.resize(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY),size,interpolation=cv2.INTER_AREA).astype("f")
    if product=="wafer2":
        # Bound reinforcement by both location-independent photometry and semantic evidence.
        evidence = .33*np.sqrt(spot_support(gray))*np.minimum(field/.06,1.)
        return np.maximum(field,evidence)
    if product=="iron_lattice":
        return field*lattice_support(gray)
    if product=="chip1":
        return axial_response(field)
    return field


def variants(product,base,robust,rgb):
    axial = axial_response(robust)
    yield "axial",axial
    yield "local",localize(product,base,rgb)
    yield "local3",localize(product,robust,rgb)
    if product!="chip1":
        yield "joint",localize(product,axial,rgb)
