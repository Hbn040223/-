"""Extract local appearance descriptors from normal images, without any defect labels."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import monotonic
import json
import cv2
import numpy as np

SEED = 20261217
BUDGET = 65536


def features(rgb):
    h,w = rgb.shape[:2]
    y,a,b = cv2.split(cv2.cvtColor(rgb,cv2.COLOR_RGB2LAB).astype("f"))
    def avg(x,n):
        return cv2.blur(x,(n,n),borderType=cv2.BORDER_REFLECT_101)
    def residual(x):
        return np.arcsinh(x/8)
    fine = y-avg(y,5)
    coarse = y-avg(y,21)
    out = [(y-128)/40,(a-128)/12,(b-128)/12,
           residual(fine),residual(coarse),residual(y-avg(y,63)),
           residual(a-avg(a,15)),residual(b-avg(b,15)),
           np.log1p(avg(np.abs(fine),5)/3),np.log1p(avg(np.abs(coarse),15)/5),
           np.broadcast_to(np.linspace(-1,1,h,dtype="f")[:,None],(h,w)),
           np.broadcast_to(np.linspace(-1,1,w,dtype="f"),(h,w))]
    return np.stack(out,axis=-1).astype("f",copy=False)


def sample(args):
    path,n,seed = args
    assert path.parts[-3:-1]==("train","good")
    blob = path.read_bytes()
    rgb = cv2.cvtColor(cv2.imdecode(np.frombuffer(blob,dtype="u1"),cv2.IMREAD_COLOR),cv2.COLOR_BGR2RGB)
    h,w = rgb.shape[:2]
    scale = 512/max(h,w)
    thumb = cv2.resize(rgb,(round(w*scale),round(h*scale)),interpolation=cv2.INTER_AREA)
    x = features(thumb).reshape(-1,12)
    rng = np.random.default_rng(seed)
    return x[rng.choice(len(x),n,replace=n>len(x))],sha256(blob).hexdigest()


def main():
    cv2.setNumThreads(1)
    data = Path("../../../runs/stage4/full30_v1/Omni-AD-30-release").resolve()
    groups = {}
    for p in sorted(data.glob("*/train/good/*.png")):
        groups.setdefault(p.parts[-4],[]).append(p)
    assert len(groups)==30 and sum(map(len,groups.values()))==2252
    dest = Path("training")
    dest.mkdir(exist_ok=True)
    start = monotonic()
    manifest = dict(seed=SEED,budget=BUDGET,code=sha256(Path(__file__).read_bytes()).hexdigest(),groups={})
    with ThreadPoolExecutor(3) as pool:
        for i,(c,paths) in enumerate(groups.items()):
            n,r = divmod(BUDGET,len(paths))
            args = [(p,n+int(j<r),SEED+i*1000+j) for j,p in enumerate(paths)]
            arrays,hashes = zip(*pool.map(sample,args),strict=True)
            x = np.concatenate(arrays)
            assert x.shape==(BUDGET,12) and np.isfinite(x).all()
            name = dest/(c+".npy")
            np.save(name,x)
            manifest["groups"][c] = dict(files={p.relative_to(data).as_posix():h for p,h in zip(paths,hashes,strict=True)},
                                          sha=sha256(name.read_bytes()).hexdigest())
            print("sampled",c,len(paths),len(x),round(monotonic()-start,1),flush=True)
    (dest/"manifest.tmp").write_text(json.dumps(manifest,sort_keys=True))
    (dest/"manifest.tmp").replace(dest/"manifest.json")
    print("COMPLETE",sum(map(len,groups.values())),flush=True)


if __name__=="__main__":
    main()
