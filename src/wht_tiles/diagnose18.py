"""Summarize original heatmap support and false positives on the dev split only."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import cv2
import numpy as np
from cache_refine14 import prepare
from refine14 import grid


def shape_stats(low,rgb):
    peak = float(low.max())
    area = float((low>=.65*peak).mean()) if peak>0 else 0.
    # Is the hottest response narrowly concentrated or typical of its vicinity?
    y,x = np.unravel_index(low.argmax(),low.shape)
    support = cv2.blur(low.astype("f"),(17,17))[y,x]/max(peak,1e-6)
    grey = cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY).astype("f")
    texture = float((np.abs(grey-cv2.blur(grey,(5,5)))>8).mean())
    return area,float(support),texture


def measure(path):
    with np.load(path) as z:
        low = grid(z["heat"])
        rgb = z["rgb"]
        mask = z["mask"]
    area,support,texture = shape_stats(low,rgb)
    f = float(mask.mean())
    return np.array([area*100,support,texture*100,f*100])


def main():
    target,_,groups,prev = prepare()
    cv2.setNumThreads(1)
    records = {}
    with ThreadPoolExecutor(3) as pool:
        for c,rows in groups.items():
            folder = target.parent/"wht_refine14_v1"/"native"/c
            assert json.loads((folder/"done.json").read_bytes())["paths"]==prev["per_class"][c]["paths"]
            x = np.stack(list(pool.map(measure,[folder/f"{j}.npz" for j in range(len(rows))])))
            defect = x[x[:,3]>0]
            a = np.median(x,axis=0)[:3].tolist()
            values = [*a,float(np.median(defect[:,3])),float(np.median(defect[:,0]))]
            records[c] = values
            print(c,*[round(v,4) for v in values],flush=True)
    (target/"shapes.json").write_text(json.dumps(records,indent=2))
    print("COMPLETE",len(records))


if __name__=="__main__":
    main()
