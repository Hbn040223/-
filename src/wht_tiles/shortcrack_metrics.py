"""Diagnostic group definitions. These labels never enter the predictor."""
import cv2
import numpy as np

METHODS=("raw","long","boost","protected")


def group_mask(mask):
    """Classify images by visible support on the official evaluation grid."""
    area=int(mask.sum())
    if not area:
        return "normal"
    if area<=10:
        return "micro"
    stats=cv2.connectedComponentsWithStats(mask.astype(np.uint8),connectivity=8)[2]
    return "long" if stats[1:,2:4].max()>=25 else "middle"


def single_ap(field,mask):
    pos=np.sort(field[mask])
    if not len(pos):
        return None
    neg=np.sort(field[~mask])
    cut,offset,count=np.unique(pos,return_index=True,return_counts=True)
    tp=len(pos)-offset
    fp=len(neg)-np.searchsorted(neg,cut)
    return float(np.dot(count/len(pos),tp/(tp+fp)))


def at70(fields,masks):
    pos=np.concatenate([a[m] for a,m in zip(fields,masks,strict=True)])
    k=int(np.ceil(.7*len(pos)))
    threshold=float(np.partition(pos,len(pos)-k)[-k])
    fp=normal_fp=0
    for a,m in zip(fields,masks,strict=True):
        count=int(np.count_nonzero((a>=threshold)&~m))
        fp+=count
        if not m.any():
            normal_fp+=count
    return dict(threshold=threshold,tp=int((pos>=threshold).sum()),fp=fp,normal_fp=normal_fp)


def subsets(groups):
    return {k:[i for i,v in enumerate(groups) if k=="all" or v in (k,"normal")]
            for k in ("micro","long","middle","all")}
