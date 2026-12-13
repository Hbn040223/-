"""Development-only diagnostic PR. No official scorer or holdout data required."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np


def pr(positive,negative):
    p=np.concatenate(positive)
    n=np.concatenate(negative)
    if not len(p) or not len(n):
        raise ValueError("Need positive and negative samples")
    n.sort()
    thresholds,counts=np.unique(p,return_counts=True)
    tp=counts[::-1].cumsum()[::-1]
    fp=len(n)-np.searchsorted(n,thresholds)
    ap=(counts*tp/(tp+fp)).sum()/len(p)
    return float(ap),float(np.max(2*tp/(len(p)+tp+fp)))


def evaluate(rows, directory, root):
    cases=json.loads((directory/"samples.json").read_bytes())
    if sorted(r["image"] for r in cases)!=sorted(r["image"] for r in rows):
        raise ValueError("Mismatched development set")
    labels={r["image"]:r for r in rows}
    positives,negatives,good,bad=[],[],[],[]
    for case in cases:
        path=case["image"]
        target=labels[path]
        token=hashlib.sha256(path.encode()).hexdigest()[:20]
        heat=np.load(directory/(token+".npy"),allow_pickle=False)
        if target["label"]:
            mask=cv2.imread(str(root/target["mask"]),cv2.IMREAD_GRAYSCALE)
            if mask is None or not mask.any():
                raise ValueError(path)
            mask=cv2.resize(mask,heat.shape[::-1],interpolation=cv2.INTER_NEAREST)>0
            bad.append(case["fast_score"])
            positives.append(heat[mask])
            negatives.append(heat[~mask])
        else:
            good.append(case["fast_score"])
            negatives.append(heat.ravel())
    ap,f1=pr(positives,negatives)
    iap,if1=pr([bad],[good])
    return dict(images=len(rows),pixel_ap=ap,pixel_f1=f1,image_ap=iap,image_f1=if1)


def main():
    parser=argparse.ArgumentParser()
    for k in ("run","data","split","out"):
        parser.add_argument("--"+k,type=Path,required=True)
    a=parser.parse_args()
    cv2.setNumThreads(1)
    dev=json.loads(a.split.read_bytes())["development"]
    products=sorted(set(v["category"] for v in dev))
    a.out.mkdir(parents=True,exist_ok=False)
    stats={}
    for name in products:
        rows=[r for r in dev if r["category"]==name]
        result=evaluate(rows,a.run/name,a.data)
        stats[name]=result
        print(name,result,flush=True)
    report=dict(scope="development only, OpenCV linear heat and nearest mask, long side 512, non-official",
                categories=len(stats),images=sum(x["images"] for x in stats.values()),
                macro={k:float(np.mean([r[k] for r in stats.values()])) for k in result if k!="images"},
                results=stats)
    (a.out/"diagnostic.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    with (a.out/"by_product.csv").open("w",newline="") as stream:
        w=csv.DictWriter(stream,fieldnames=["category",*result.keys()])
        w.writeheader()
        for name,result in stats.items():
            w.writerow(dict(category=name,**result))


if __name__=="__main__":
    main()
