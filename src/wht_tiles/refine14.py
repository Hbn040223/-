"""One common, label-free correction of image and pixel confidence."""
import cv2
import numpy as np
from skimage.transform import resize

METHODS = ("base","prior","anchor","appearance","joint")


def grid(heat):
    h,w = heat.shape
    scale = 512/max(h,w)
    shape = (round(h*scale),round(w*scale))
    return resize(heat.astype(np.float64),shape,order=1,anti_aliasing=False,
                  preserve_range=True).clip(0,1) if shape!=(h,w) else heat.astype(np.float64)


def appearance_vote(low,rgb):
    """Estimate local evidence for each shade/texture, shrinking sparse bins to the tile mean."""
    h,w = low.shape
    lab = cv2.cvtColor(rgb,cv2.COLOR_RGB2Lab).astype(np.int32)
    light = lab[:,:,0]
    band = light.astype("f")-cv2.blur(light.astype("f"),(7,7))
    rough = np.minimum((cv2.blur(np.abs(band),(5,5))/7).astype(np.int32),3)
    logp = np.log(low.astype("f")+.002)
    yy,xx = np.ogrid[:h,:w]
    response = np.zeros_like(logp)
    for side,shift,offset in ((32,0,0),(32,16,8),(64,0,8),(64,32,0)):
        tile = (yy+shift)//side*((w+shift)//side+1)+(xx+shift)//side
        # Compress the chroma range around neutral. Include both raw tone and local roughness.
        tone = (light+offset)//16
        a = np.clip((lab[:,:,1]-96+offset)//16,0,4)
        b = np.clip((lab[:,:,2]-96+offset)//16,0,4)
        code = ((tone*5+a)*5+b)*4+rough
        key = (tile*1700+code).ravel()
        local = np.bincount(tile.ravel(),logp.ravel())/np.maximum(1,np.bincount(tile.ravel()))
        center = logp-local[tile].astype("f")
        n = np.bincount(key)
        vote = np.bincount(key,center.ravel())/(n+12)
        response += vote[key].reshape(h,w).astype("f")
    return cv2.GaussianBlur((response*.125).clip(-.45,.45),(3,3),.65)


def factors(low,score):
    # Match heatmap scale to image confidence using a robust top 0.1% mean.
    n = max(1,low.size//1000)
    peak = np.partition(low.ravel(),low.size-n)[-n:].mean()
    return float(np.sqrt((score+.01)/1.01)),float(np.clip(np.sqrt((score+.01)/(peak+.01)),.25,4)/4)


def adjust(heat,low,rgb,score,method):
    if method=="base":
        return heat
    prior,anchor = factors(low,score)
    if method in ("prior","anchor"):
        return heat*(prior if method=="prior" else anchor)
    if method not in ("appearance","joint"):
        raise ValueError(method)
    vote = appearance_vote(low,rgb)
    mult = cv2.resize(np.exp(vote-.45),heat.shape[1::-1])
    return heat*mult*(anchor if method=="joint" else 1.)


def predict(model,image,recipe,templates,method):
    from integrated12 import predict as original
    score,heat = original(model,image,recipe,templates)
    low = grid(heat)
    rgb = cv2.resize(np.asarray(image.convert("RGB")),low.shape[::-1],interpolation=cv2.INTER_AREA)
    return score,adjust(heat,low,rgb,score,method)
