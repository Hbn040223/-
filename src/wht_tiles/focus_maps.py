"""Four local refinements. Only the RGB image and normal bank retrieval are used at inference."""
from pathlib import Path
import cv2
import numpy as np

LED="led"
BOTTLE="infusion_bottle_bottom5"
PART="work_piece14"
LABEL="nameplate7"
TARGETS=(LED,BOTTLE,PART,LABEL)


def blur(x,s):
    return cv2.GaussianBlur(x,(0,0),s)


def grey(rgb):
    return cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY).astype(np.float32)


def sat(a,scale):
    a=np.maximum(a,0)
    return a/(scale+a)


def ring(rgb):
    """Fit the leading edge of the reflecting rim, unroll, compare to angular neighbours."""
    y=grey(cv2.resize(rgb,(340,340)))
    contours=cv2.findContours(np.uint8(y>205),cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE)[0]
    center=(169.5,169.5)
    if contours:
        c=max(contours,key=cv2.contourArea)
        if len(c)>4 and 3e4<cv2.contourArea(c)<5.5e4:
            center=cv2.fitEllipse(c)[0]
    n=1024
    t=np.arange(n,dtype=np.float32)[:,None]*(2*np.pi/n)
    u,v=np.cos(t),np.sin(t)
    def sample(r):
        return cv2.remap(y,(center[0]+r*u).astype("f"),(center[1]+r*v).astype("f"),
                         cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    radius=np.arange(129,171,dtype=np.float32)
    raw=sample(radius)
    edge=(cv2.GaussianBlur(raw,(3,5),.9)>142).argmax(1).astype("f")+129
    A=np.hstack([np.ones_like(t),u,v,np.cos(2*t),np.sin(2*t)])
    ok=(edge>130)&(edge<167)
    fit=np.full(n,147.,np.float32)
    for _ in range(4):
        if ok.sum()<n//2:
            break
        fit=A@np.linalg.lstsq(A[ok],edge[ok],rcond=None)[0]
        ok=np.abs(edge-fit)<2.5
    offsets=np.arange(-16,25,dtype="f")
    polar=sample(fit[:,None]+offsets)
    def smooth(a,s,rad=1):
        pad=int(3*s)+1
        return cv2.GaussianBlur(np.pad(a,((pad,pad),(0,0)),mode="wrap"),
                                (0,0),rad,sigmaY=s)[pad:-pad]
    diff=smooth(polar,2,.65)-smooth(polar,53,.65)
    diff=.65*diff+.35*(smooth(polar,2,.65)-np.median(smooth(polar,2,.65),axis=0))
    dist=smooth(np.abs(diff),5,2.2)
    trail=smooth(np.maximum(diff,0),4,1.6)
    zone=np.exp(-.5*((offsets-4.2)/6.2)**2)
    strength=smooth(np.max(dist,axis=1,keepdims=True),6,.5)
    shape=dist*zone
    light=trail*zone
    yy,xx=np.mgrid[0:340,0:340].astype("f")
    ang=np.mod(np.arctan2(yy-center[1],xx-center[0])*(n/(2*np.pi)),n)
    rr=np.hypot(xx-center[0],yy-center[1])
    align=rr-np.interp(ang,np.arange(n),fit,period=n)+16
    def back(m):
        data=np.vstack([m,m[:1]]).astype("f")
        a=cv2.remap(data,align.astype("f"),ang.astype("f"),cv2.INTER_LINEAR)
        return cv2.resize(a,rgb.shape[1::-1]).clip(0,1)
    return {"rim":back(np.broadcast_to(zone,dist.shape)),
            "bend":back(sat(shape,30)*sat(strength,35)),
            "ridge":back(sat(light,20)*sat(strength,35)),
            "arc":back(sat(strength,35)**2*zone)}


def opposing(x,d):
    """Directional contrast against samples on both sides of a pixel."""
    h,w=x.shape[:2]
    b=round(d*.707)
    p=cv2.copyMakeBorder(x,d,d,d,d,cv2.BORDER_REFLECT_101)
    pos=[]
    for dy,dx in ((0,d),(d,0),(b,b),(b,-b)):
        a=p[d+dy:d+dy+h,d+dx:d+dx+w]
        z=p[d-dy:d-dy+h,d-dx:d-dx+w]
        pos.append(np.maximum(0,x-np.maximum(a,z)))
    return np.stack(pos)


def particle(rgb, *, valley_only=False):
    y=grey(rgb)
    if not valley_only:
        x=-blur(y,1.1)
        thin=opposing(x,5)
        wide=opposing(x,12)
        dark=np.maximum(thin.max(0),wide.max(0)*.7)
        body=np.maximum(thin.mean(0),wide.mean(0)*.7)
        # Downweight specular ridges and solid, one-sided glass boundaries.
        high=blur(np.maximum(y-blur(y,6),0),5)
        weight=1/(1+high/9)
        response=blur(dark*weight,2.4)
        # Isolated dark fibres are often next to a narrow reflection.
        # Restrict evidence from highlights without masking the bottle's outer ring.
    trough=blur(np.maximum(cv2.medianBlur(y.astype(np.uint8),29).astype("f")-y,0),2)
    glare=blur(np.maximum(y-blur(y,9),0),6)
    valley=trough/(1+glare*.25)
    if valley_only:
        return {"valley":sat(valley,9)}
    return {"thread":sat(response,14),"blob":sat(blur(body*weight,2),8),
            "cloud":sat(blur(response,5),8),"valley":sat(valley,9),
            "fibre":sat(blur(valley,3.5),4)*sat(blur(dark,3.5),6)}


def speck(rgb):
    x=rgb.astype("f")
    a=blur(x,1.7)
    b=blur(x,3.5)
    fine=a-blur(x,5)
    wide=b-blur(x,10)
    light=np.maximum(np.max(fine,2),np.max(wide,2))
    color=np.maximum(np.ptp(fine,axis=2),np.ptp(wide,axis=2))
    # Spots are brighter than their surroundings in more than one direction.
    v1=opposing(cv2.cvtColor(a,cv2.COLOR_RGB2GRAY),7)
    v2=opposing(cv2.cvtColor(b,cv2.COLOR_RGB2GRAY),14)
    dot=np.maximum(v1.mean(0),v2.mean(0))
    mixed=np.maximum(dot,light*.35+color*.25)
    h,w=dot.shape
    yy,xx=np.ogrid[-1:1:h*1j,-1:1:w*1j]
    r=np.hypot(yy,xx)
    gate=(.05+.95*np.clip((1-r)*36,0,1)*np.clip((r-.125)*30,0,1)).astype("f")
    tangent=cv2.cvtColor(a,cv2.COLOR_RGB2GRAY)
    ty,tx=xx/np.maximum(r,.01),-yy/np.maximum(r,.01)
    y,x0=np.mgrid[:h,:w].astype("f")
    def rotate(d):
        return cv2.remap(tangent,(x0+d*tx).astype("f"),(y+d*ty).astype("f"),cv2.INTER_LINEAR)
    tang=np.maximum.reduce([tangent-np.maximum(rotate(d),rotate(-d)) for d in (8,14)])
    return {"point":sat(blur(dot,1.6),3),"glow":sat(blur(light,1.3),4)*gate,
            "tangent":sat(blur(tang,2),3)*gate,
            "color":sat(blur(color,1.6),2)*gate,"spot":sat(blur(mixed,2),3)*gate}

def normal_prints(data):
    """Cache only normal training prints at native resolution, preserving fine strokes."""
    files=sorted((Path(data)/LABEL/"train/good").glob("*.png"))
    assert len(files)==6
    return [cv2.imdecode(np.fromfile(f,np.uint8),0) for f in files]


def missing(rgb,templates, *, axis_only=False, pool=None):
    x=grey(rgb)
    h,w=x.shape
    size=(w,h)
    def register(y):
        y=cv2.resize(y,size).astype("f")
        M=np.eye(2,3,dtype="f")
        try:
            _,mat=cv2.findTransformECC(cv2.resize(x,None,fx=.5,fy=.5),
                cv2.resize(y,None,fx=.5,fy=.5),M.copy(),cv2.MOTION_EUCLIDEAN,
                (cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,22,1e-5),None,5)
            mat[:,2]*=2
            if np.max(np.abs(mat[:,2]))<.05*w and abs(mat[1,0])<.06:
                M=mat
        except cv2.error:
            pass
        return cv2.warpAffine(y,M,size,flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderValue=255)
    refs=np.stack(list(pool.map(register, templates)) if pool else [register(t) for t in templates])
    ink=np.clip((239-refs)/180,0,1)
    # Variable serial numbers and barcodes disagree across normal prints.
    uncertainty=blur(ink.std(0),9)
    agreement=np.exp(-uncertainty*10)
    ref=ink.mean(0)
    if not axis_only:
        diff=(x-refs.mean(0))/190
        def absent(d):
            low=cv2.erode(x,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*d+1,2*d+1)))
            return ref*np.clip((low-110)/130,0,1)*agreement
        small=absent(2)
        large=absent(5)
        faint=np.maximum(diff,0)*agreement
        persistent=np.clip(cv2.blur(ref,(5,65))+cv2.blur(ref,(65,5)),0,1)
    strength=np.clip((cv2.erode(x,np.ones((9,9),np.uint8))-92)/144,0,1)
    if not axis_only:
        lost=persistent*strength*ref
        coherent=np.maximum(cv2.blur(lost,(5,41)),cv2.blur(lost,(41,5)))
        # A long printed line can vary slightly in position and density across templates.
    lines=np.maximum(cv2.blur(ref,(5,85)),cv2.blur(ref,(85,5)))
    absent_line=lines*strength*ref*blur(agreement,7)**.5
    axis=np.maximum(cv2.blur(absent_line,(5,41)),cv2.blur(absent_line,(41,5)))
    if axis_only:
        return {"axis":blur(axis,1.7)}
    return {"gap":blur(small,2.1),"fade":blur(faint,2.5),
            "long":blur(coherent,1.7),"axis":blur(axis,1.7),
            "stroke":blur(large,2.6),"line":np.maximum(
                cv2.blur(large,(5,29)),cv2.blur(large,(29,5)))}


def signals(group,rgb,templates):
    if group==LED:
        return ring(rgb)
    if group==BOTTLE:
        return particle(rgb)
    if group==PART:
        return speck(rgb)
    if group==LABEL:
        return missing(rgb,templates)
    return {}


def combine(base,maps):
    """Fixed grid of spatial and detector evidence weights."""
    yield "keep",base
    for key,ev in maps.items():
        ev=ev.astype("f").clip(0,1)
        yield key+"_mild",base*(.12+.88*ev)
        yield key+"_soft",base*np.sqrt(.03+.97*ev)
        yield key+"_joint",np.sqrt(base*ev)
        yield key+"_strong",np.sqrt(ev*np.sqrt(base*ev))
        yield key+"_only",ev


def predict(model,image,recipe,templates):
    import torch
    from stable_maps import raw_predictions,generate
    with torch.inference_mode():
        parts=raw_predictions(model,image)
        base,method=recipe.get(parts[1],["baseline","keep"])
        field=next(v for k,v in generate(model,parts,{base}) if k==base)
        if method=="keep":
            return parts[0],field
        maps=signals(parts[1],parts[3],templates)
        return parts[0],next(v for k,v in combine(field,maps) if k==method)
