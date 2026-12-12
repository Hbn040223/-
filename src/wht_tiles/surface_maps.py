"""Extra dev-only study for two global-only routes. Uses retrieved normals, never products from paths."""
import numpy as np
import cv2
import torch
from focus_maps import blur,grey,sat,opposing,combine
from stable_maps import raw_predictions,generate

TARGETS=("capacitor1","wafer2")


def wafer(rgb,templates):
    """Compare both polarities against a position-tolerant normal intensity envelope."""
    shape=templates[0].shape[1::-1]
    img=cv2.resize(grey(rgb),shape,interpolation=cv2.INTER_AREA)
    refs=np.stack([grey(cv2.resize(t,shape)) for t in templates])
    mu=refs.mean(0)
    spread=refs.std(0)
    kernel=np.ones((5,5),np.uint8)
    high=cv2.dilate(mu,kernel)
    low=cv2.erode(mu,kernel)
    # Local changes in illumination occur even in healthy parts.
    shading=blur(np.clip(img-mu,-28,28),9)
    y=img-shading
    scale=7+blur(spread,1.5)
    down=np.maximum(low-y,0)
    up=np.maximum(y-high,0)
    texture=blur(np.abs(img-blur(img,3)),2)
    reftexture=blur(np.mean([np.abs(t-blur(t,3)) for t in refs],0),2)
    smooth=1+np.maximum(reftexture-texture,0)/(reftexture+3)
    contrast=(mu-y)/(scale+.3*(high-low))
    fields={"black":sat(down/scale,4),"polarity":sat((down+up)/scale,5),
            "strength":sat(np.abs(contrast),4),"relative":sat(contrast,4),
            "grain":sat((down+.65*up)*smooth/scale,7),
            "unscaled":sat(down+.65*up,55)}
    return {k:cv2.resize(blur(v,.85),rgb.shape[1::-1]) for k,v in fields.items()}


def burn(rgb):
    """Suppress bright packaging and metal highlights, localize dark crease evidence."""
    y=grey(rgb)
    r,g,b=rgb.astype("f").transpose(2,0,1)
    polymer=np.clip((115-y)/50,0,1)*np.clip((b-g+8)/16,0,1)*np.clip((r-g+10)/18,0,1)
    body=blur(polymer,8)
    sy,sx=np.mgrid[-1:1:y.shape[0]*1j,-1:1:y.shape[1]*1j].astype("f")
    # Estimate the horizontal band through the electrode pair from normal surface colour.
    weights=body*np.exp(-4*sx*sx-5*sy*sy)
    center=(weights*sy).sum()/max(1,weights.sum())
    stripe=np.exp(-.5*((sy-center)/.128)**2)
    x=-blur(y,1.05)
    dark=np.maximum(opposing(x,5).max(0),.8*opposing(x,10).max(0))
    crease=blur(sat(dark,15),1.5)
    glow=sat(blur(np.maximum(y-blur(y,4),0),2),8)
    shadow=np.clip((78-y)/52,0,1)
    return {"body":body,"crease":crease*body,"shadow":shadow*body,
            "band":stripe*body,"char":stripe*body*(.22+.78*crease),
            "pit":stripe*body*(.16+.84*shadow),"rough":stripe*body*(.18+.82*np.maximum(crease,glow))}


def local_signals(parts):
    if parts[1]=="capacitor1":
        return burn(parts[3])
    if parts[1]=="wafer2":
        return wafer(parts[3],parts[6])
    return {}


def baseline(model,parts,key):
    return next(m for k,m in generate(model,parts,{key}) if k==key)


def updated(parts,field,key):
    if key=="keep":
        return field
    return next(m for k,m in combine(field,local_signals(parts)) if k==key)


@torch.inference_mode()
def predict(model,image,recipe,templates):
    from focus_maps import signals
    parts=raw_predictions(model,image)
    key,first,second=recipe.get(parts[1],["baseline","keep","keep"])
    field=baseline(model,parts,key)
    if first!="keep":
        assert second=="keep"
        maps=signals(parts[1],parts[3],templates)
        field=next(m for k,m in combine(field,maps) if k==first)
    return parts[0],updated(parts,field,second)
