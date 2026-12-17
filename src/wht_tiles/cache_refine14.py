"""Dev-only paired replay. Archive one unmodified native heatmap per image."""
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from time import monotonic
import cv2
import numpy as np
import torch
from run_multi10 import setup_paths

DEV = "019d4d90856e418f96adbd070684ee823cdcc8737d1224b5ccf87b9d9c74abc3"


def prepare():
    target,surface,folders = setup_paths()
    from tile_bank import read,digest,PROJECT,SPLIT_HASH
    prior = target.parent/"wht_integrated12_v1"/"summary.json"
    assert digest(prior)==DEV
    prev = read(prior)
    cfg = prev["config"]
    assert digest(surface/"frozen.json")==cfg["recipe"]
    for name,h in cfg["code"].items():
        assert digest(target/name)==h,name
    for folder in folders[1:]:
        check = read(folder/("trial/selection.json" if folder==folders[-1] else "frozen.json"))
        for name,h in check["config"]["code"].items():
            assert digest(folder/name)==h,name
    split = PROJECT/"项目记录/第二阶段/验证划分.json"
    assert digest(split)==SPLIT_HASH==cfg["split"]
    groups = defaultdict(list)
    for row in read(split)["development"]:
        groups[row["category"]].append(row)
    assert len(groups)==30 and len({r["image"] for rows in groups.values() for r in rows})==1760
    for c,rows in groups.items():
        assert [r["image"] for r in rows]==prev["per_class"][c]["paths"]
    return target,read(surface/"frozen.json")["recipe"],groups,prev


def save(path,row,image,heat):
    from stability_study import truth
    assert heat.shape==image.size[::-1] and np.isfinite(heat).all() and 0<=heat.min()<=heat.max()<=1
    mask = truth(row,image.size)
    rgb = cv2.resize(np.asarray(image),mask.shape[::-1],interpolation=cv2.INTER_AREA)
    np.savez(path,heat=heat,rgb=rgb,mask=mask)


@torch.inference_mode()
def main():
    target,recipe,groups,prev = prepare()
    from tile_bank import setup,DATA,write,digest
    from tiled_match import TiledMatcher
    from focus_maps import normal_prints
    from stability_study import load_one
    from integrated12 import predict
    setup()
    torch.cuda.set_per_process_memory_fraction(.15,0)
    model = TiledMatcher()
    templates = normal_prints(DATA)
    order = sorted(groups,key=lambda k:(k!="wafer2",-len(groups[k]),k))
    t = monotonic()
    total = 0
    for c in order:
        rows = groups[c]
        dest = target/"native"/c
        dest.mkdir(exist_ok=True,parents=True)
        ref = prev["per_class"][c]
        if not (dest/"done.json").exists():
            print("start",c,len(rows),total,round(monotonic()-t,1),flush=True)
            scores = []
            with ThreadPoolExecutor(3) as dec,ThreadPoolExecutor(2) as cpu:
                q = deque(dec.submit(load_one,r) for r in rows[:5])
                pending = deque()
                for j,row in enumerate(rows):
                    image = q.popleft().result()
                    if j+5<len(rows):
                        q.append(dec.submit(load_one,rows[j+5]))
                    score,field = predict(model,image,recipe,templates)
                    assert abs(score-ref["scores"][j])<1e-6
                    scores.append(score)
                    pending.append(cpu.submit(save,dest/f"{j}.npz",row,image,field))
                    if len(pending)>=4:
                        pending.popleft().result()
                    if (j+1)%50==0:
                        print("progress",c,j+1,round(monotonic()-t,1),flush=True)
                for job in pending:
                    job.result()
            write(dest/"done.json",dict(dev=DEV,code=digest(target/"cache_refine14.py"),
                                       scores=scores,paths=ref["paths"]))
        total += len(rows)
    print("COMPLETE",total,round(monotonic()-t,1),torch.cuda.max_memory_allocated()/2**20,flush=True)


if __name__=="__main__":
    main()
