"""Run the frozen single-image entry point on 60 diagnostic and 160 further development images."""
from pathlib import Path
from time import monotonic
import numpy as np
import torch
from tile_bank import DATA,PROJECT,SPLIT_HASH,digest,read,write
from stability_study import truth,fetch,ev,pixel_metrics,image_metrics
from focus_maps import normal_prints
from structure_refine import predict,PRODUCTS

LOCK="80fca10de21998c393d16ee210d34bd848ca376fb27d734665b695318a7f8d12"


def evaluate(rows,scores,fields,masks):
    return dict(**pixel_metrics(fields,masks,ev),**image_metrics(rows,scores))


@torch.inference_mode()
def run(target,surface,model):
    previous=target.parent/"wht_heatmap_v1"/"summary.json"
    assert digest(previous)=="9d4e0da36aaebebcdd50ee60f7a25efd12c1bd8f90c322bc6edd1b8be217f527"
    src=PROJECT/"项目记录/第二阶段/验证划分.json"
    assert digest(src)==SPLIT_HASH and digest(target/"structure_refine.py")==LOCK
    original=read(previous)
    config=dict(code={name:digest(target/name) for name in
                       ("run_structure.py","structure_refine.py","structure_study.py")},
                source=digest(previous),split=SPLIT_HASH,base=digest(surface/"frozen.json"))
    split=read(src)
    dev={r["image"]:r for r in split["development"]}
    pilot=set(read(Path("dev536.json")))
    assert len(dev)==1760 and len(pilot)==536 and not set(dev).intersection(r["image"] for r in split["holdout"])
    recipe=read(surface/"frozen.json")["recipe"]
    templates=normal_prints(DATA)
    output={}
    for i,c in enumerate(PRODUCTS):
        all_rows,all_scores,all_fields,all_masks=[],[],[],[]
        tic=monotonic()
        result={}
        for phase in ("pilot","extra"):
            reference=original[phase+str(i)]
            paths=reference["paths"]
            assert set(paths)=={p for p in dev if dev[p]["category"]==c and (p in pilot)==(phase=="pilot")}
            rows=[dev[p] for p in paths]
            scores,fields,masks=[],[],[]
            for n,(r,im) in enumerate(zip(rows,fetch(rows),strict=True),1):
                score,field=predict(model,im,recipe,templates)
                assert abs(score-reference["scores"][n-1])<1e-6
                assert field.shape==im.size[::-1] and np.isfinite(field).all() and 0<=field.min() and field.max()<=1
                mask=truth(r,im.size)
                scores.append(score)
                fields.append(ev._resize_amap(field,*mask.shape) if field.shape!=mask.shape else field.astype(np.float64))
                masks.append(mask)
                if n%20==0:
                    print("progress",c,phase,n,len(rows),round(monotonic()-tic,1),flush=True)
            result[phase]=evaluate(rows,scores,fields,masks)
            print("evaluated",c,phase,len(rows),result[phase],flush=True)
            all_rows.extend(rows)
            all_scores.extend(scores)
            all_fields.extend(fields)
            all_masks.extend(masks)
        result["combined"]=evaluate(all_rows,all_scores,all_fields,all_masks)
        result["seconds"]=monotonic()-tic
        result["count"]=len(all_rows)
        write(target/(c+".json"),result)
        output[c]=result
        print("combined",c,result["combined"],flush=True)
    assert sum(v["count"] for v in output.values())==220
    write(target/"summary.json",dict(config=config,metrics=output,peak_mib=torch.cuda.max_memory_allocated()/2**20))
    print("COMPLETE",flush=True)
