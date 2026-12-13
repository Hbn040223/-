"""Offline rank and false-positive diagnostics. Masks are used only for measurement."""
from hashlib import sha256
from pathlib import Path
import json
import sys
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
RUN=ROOT/"runs/stage6/wht_heatmap_v1"
DATA=ROOT.parent/"Omni-AD-30-release"
OUT=ROOT/"reports/wht-heatmap"
ARCHIVE=ROOT/"runs/stage6/wht_tiles_55_v1"
SPLIT=ROOT.parent/"项目记录/第二阶段/验证划分.json"
sys.path[:0]=[str(ROOT.parent/"赛事资料/官方离线评测脚本"),str(ARCHIVE)]
import eval_offline as ev

NAMES=("infusion_bottle_bottom5","ceramic_wafer","air_conditioner_filter")
LABELS=dict(zip(NAMES,("输液瓶底","陶瓷片","空调滤网")))
cv2.setNumThreads(1)


def read(f):
    return json.loads(f.read_bytes())


def digest(f):
    return sha256(f.read_bytes()).hexdigest()


def write(f,x):
    f.parent.mkdir(exist_ok=True,parents=True)
    f.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")


def load(phase,j):
    assert phase in ("pilot","extra") and j in range(3)
    name=f"{phase}{j}"
    info=read(RUN/(name+".json"))
    config=info["config"]
    assert info["category"]==NAMES[j] and config["split"]==digest(SPLIT)
    for file,value in config["code"].items():
        assert sha256(Path(__file__).with_name(file).read_bytes().replace(b"\r\n",b"\n")).hexdigest()==value
    assert config["source"]==digest(ROOT/"reports/wht-synthetic/summary.json")
    assert config["recipe"]==digest(ROOT/"reports/wht-surface-60/frozen.json")
    paths=info["paths"]
    split=read(SPLIT)
    rows={r["image"]:r for r in split["development"] if r["category"]==NAMES[j]}
    first=read(ARCHIVE/"dev536.json")
    expected=[k for k in first if k in rows] if phase=="pilot" else [k for k in rows if k not in first]
    assert paths==expected and not set(paths).intersection(r["image"] for r in split["holdout"])
    assert len(paths)==len(set(paths))==len(info["groups"])==len(info["scores"])
    src=RUN/(name+".npz")
    assert info["sha"]==digest(src)
    with np.load(src,allow_pickle=False) as f:
        a,p,b=(f[k] for k in ("base","prob","old"))
    assert a.shape==p.shape==b.shape and a.shape[0]==len(paths)
    assert all(np.isfinite(m).all() and 0<=m.min() and m.max()<=1 for m in (a,p,b))
    masks=np.zeros_like(a,dtype=bool)
    for i,k in enumerate(paths):
        r=rows[k]
        if r["label"]:
            gt=ev.load_gt_mask(str(DATA/r["mask"]))
            masks[i]=ev._resize_mask(gt,*a[i].shape) if gt.shape!=a[i].shape else gt
            assert masks[i].any()
    return info,a,p,b,masks


def rgb(path):
    im=cv2.imdecode(np.fromfile(DATA/path,np.uint8),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
    return cv2.cvtColor(im,cv2.COLOR_BGR2RGB)


def ap(scores,masks):
    pos=np.sort(scores[masks])
    if not len(pos):
        raise ValueError("Missing positive pixels")
    neg=np.sort(scores[~masks])
    cuts,starts,n=np.unique(pos,return_index=True,return_counts=True)
    tp=len(pos)-starts
    fp=len(neg)-np.searchsorted(neg,cuts)
    return float((n*(tp/(tp+fp))).sum()/len(pos))


def at_recall(scores,mask,recall=.7):
    pos=scores[mask]
    n=int(np.ceil(len(pos)*recall))
    cut=np.partition(pos,len(pos)-n)[-n]
    selected=scores>=cut
    tp=selected&mask
    fp=selected&~mask
    return tp,fp,float(cut)


def fp_breakdown(scores,mask):
    tp,fp,cut=at_recall(scores,mask)
    pure=~mask.any(axis=(1,2))
    far=np.stack([cv2.dilate(m.astype(np.uint8),np.ones((7,7),np.uint8))==0 for m in mask])
    n=int(fp.sum())
    return dict(cut=cut,tp=int(tp.sum()),fp=n,normal=int(fp[pure].sum()),near=int((fp&~far).sum()),
                distant=int((fp[~pure]&far[~pure]).sum()),precision=float(tp.sum()/max(1,tp.sum()+n)))


def rank_diagnostics(a,p,b,mask):
    tp,fp,_=at_recall(a,mask)
    # Compare a fixed set of pixels from the original PR curve, before the gate.
    def stats(m):
        if not m.any():
            return None
        return dict(p_mean=float(p[m].mean()),p_median=float(np.median(p[m])),
                    retention=float(np.mean(b[m]/np.maximum(a[m],1e-12))))
    per_image=[]
    gain=[]
    for i,m in enumerate(mask):
        if m.any():
            left,right=ap(a[i],m),ap(b[i],m)
            per_image.append(dict(index=i,pixels=int(m.sum()),A=left,B=right,delta=right-left))
        # Keep only the image-specific score scale of the old fusion as a diagnostic.
        h=a[i].ravel()
        k=max(1,len(h)//1000)
        top=np.argpartition(h,-k)[-k:]
        gain.append(float(np.mean(b[i].ravel()[top]/np.maximum(1e-12,h[top]))))
    g=np.maximum(np.array(gain)[:,None,None],1e-6)
    return dict(defects=stats(tp),false_alarms=stats(fp),A=fp_breakdown(a,mask),B=fp_breakdown(b,mask),
                images=per_image,image_scale_only=ap(a*g,mask),scale_removed=ap(b/g,mask))


def diagnose():
    result={}
    for j,c in enumerate(NAMES):
        info,a,p,b,mask=load("pilot",j)
        for key,x in (("A",a),("B",b)):
            assert abs(ap(x,mask)-info["metrics"][key]["pixel_ap"])<1e-5
        result[c]=rank_diagnostics(a,p,b,mask)
        print(c,"routes",set(info["groups"]),"replay",info["replay_error"])
        print({k:v for k,v in result[c].items() if k!="images"})
        print([(r["index"],r["pixels"],round(100*r["A"],2),round(100*r["delta"],2))
               for r in result[c]["images"]])
    write(OUT/"diagnosis.json",result)


if __name__=="__main__":
    diagnose()
