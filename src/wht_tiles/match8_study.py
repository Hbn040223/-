"""Resume paired trials per image, with no holdout inference."""
from pathlib import Path
from time import monotonic
import numpy as np
import torch

from tile_bank import PROJECT,SPLIT_HASH,read,write,digest
from stability_study import fetch,truth,ev
from match8_maps import PRODUCTS,METHODS,compare


@torch.inference_mode()
def run(target,surface,model):
    split = PROJECT/"项目记录/第二阶段/验证划分.json"
    assert digest(split)==SPLIT_HASH
    data = read(split)
    dev = {row["image"]:row for row in data["development"]}
    assert len(dev)==1760 and set(dev).isdisjoint(r["image"] for r in data["holdout"])
    first = read(Path("dev536.json"))
    recipe = read(surface/"frozen.json")["recipe"]
    config = dict(split=digest(split),recipe=digest(surface/"frozen.json"),methods=list(METHODS),
                  code={f:digest(target/f) for f in ("match8_maps.py","match8_study.py","run_match8.py")})
    previous = {}
    for product in PRODUCTS:
        ref = read(target.parent/"wht_global30_v4"/"development"/(product+".json"))
        assert ref["config"]["base"]==config["recipe"] and ref["config"]["split"]==config["split"]
        assert ref["paths"]==[p for p,r in dev.items() if r["category"]==product]
        previous.update(zip(ref["paths"],zip(ref["scores"],ref["routes"],strict=True),strict=True))
    keys = [p for p in first if p in previous]
    extra = [p for p in previous if p not in keys]
    assert len(keys)==60 and len(extra)==316 and len(set(keys+extra))==376
    manifest = dict(config=config,paths=keys+extra)
    if (target/"manifest.json").exists():
        assert read(target/"manifest.json")==manifest
    else:
        write(target/"manifest.json",manifest)
    start = monotonic()
    for phase,offset,paths in (("pilot",0,keys),("extra",60,extra)):
        if phase=="extra":
            print("Pilot complete",flush=True)
            if (target/"pilot_only").exists():
                return
        todo = [(offset+i,k) for i,k in enumerate(paths) if not (target/f"{offset+i:03d}.npz").exists()]
        rows = [dev[k] for _,k in todo]
        for (index,path),image in zip(todo,fetch(rows),strict=True):
            score,group,fields,rates = compare(model,image,recipe)
            expected,route = previous[path]
            assert abs(score-expected)<1.e-6 and group==route==dev[path]["category"], (path,score,expected,group)
            shape = ev.target_size(image.height,image.width,512)
            out = {}
            for key,heat in fields:
                assert heat.shape==image.size[::-1] and np.isfinite(heat).all()
                assert 0 <= heat.min() and heat.max() <= 1
                out[key] = ev._resize_amap(heat,*shape).astype("f")
            assert list(out)==list(METHODS)
            tmp = target/"item.tmp.npz"
            np.savez(tmp,index=index,score=score,rates=rates,**out)
            tmp.replace(target/f"{index:03d}.npz")
            if (index+1)%5==0 or index==0:
                print(phase,index+1,group,round(monotonic()-start,2),flush=True)
    print("COMPLETE",round(monotonic()-start,1),flush=True)
