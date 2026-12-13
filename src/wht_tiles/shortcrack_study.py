"""Full frozen GPU replay. Measure all variants before reading each annotation."""
from pathlib import Path
from time import monotonic
from collections import Counter
import numpy as np
import torch
from tile_bank import DATA,PROJECT,SPLIT_HASH,digest,read,write
from stability_study import truth,fetch,ev,pixel_metrics,image_metrics
from focus_maps import normal_prints
from structure_refine import CERAMIC
from shortcrack import predict
from shortcrack_metrics import METHODS,group_mask,single_ap,at70,subsets


@torch.inference_mode()
def run(target,surface,model):
    src=PROJECT/"项目记录/第二阶段/验证划分.json"
    archive=target.parent/"wht_structure_v1"/"summary.json"
    assert digest(archive)=="25dccc225e48ef0b0a96ba878d1462eb6d4564b137a7f858ff6cfaed21ababa5"
    assert digest(src)==SPLIT_HASH
    assert digest(target/"shortcrack.py")=="bbea241569c610af40f352f062a3c6806ce356068132b4ad6f70bd3afa34b3cb"
    cfg=dict(code={k:digest(target/k) for k in ("run_shortcrack.py","shortcrack.py",
             "shortcrack_metrics.py","shortcrack_study.py")},parent=digest(archive),split=digest(src),
             recipe=digest(surface/"frozen.json"))
    split=read(src)
    rows=[r for r in split["development"] if r["category"]==CERAMIC]
    paths=[r["image"] for r in rows]
    assert len(paths)==len(set(paths))==113 and set(paths).isdisjoint(r["image"] for r in split["holdout"])
    recipe=read(surface/"frozen.json")["recipe"]
    templates=normal_prints(DATA)
    fields={k:[] for k in METHODS}
    labels,groups,scores,records=[],[],[],[]
    start=monotonic()
    for i,(row,im) in enumerate(zip(rows,fetch(rows),strict=True)):
        score,route,maps=predict(model,im,recipe,templates,compare=True)
        assert route==CERAMIC and np.isfinite(score)
        changed=not np.array_equal(maps["long"],maps["protected"])
        # Check the ordinary single-output entry against the shared-feature comparison.
        if i==0 or changed:
            s,replay=predict(model,im,recipe,templates)
            assert s==score and np.array_equal(replay,maps["protected"])
            del replay
        mask=truth(row,im.size)
        group=group_mask(mask)
        groups.append(group)
        labels.append(mask)
        scores.append(score)
        individual={}
        for key in METHODS:
            field=maps[key]
            assert field.shape==im.size[::-1] and np.isfinite(field).all() and 0<=field.min() and field.max()<=1
            if key in ("protected","boost") and np.array_equal(field,maps["long"]):
                grid=fields["long"][-1]
            else:
                grid=ev._resize_amap(field,*mask.shape)
            fields[key].append(grid)
            individual[key]=single_ap(grid,mask)
        records.append(dict(index=i,group=group,area=int(mask.sum()),changed=changed,ap=individual))
        del maps,field
        if (i+1)%10==0:
            print("replayed",i+1,round(monotonic()-start,1),flush=True)
    counts=dict(Counter(groups))
    assert counts==dict(micro=7,long=54,middle=6,normal=46),counts
    print("groups",counts,"changed",dict(Counter(r["group"] for r in records if r["changed"])),flush=True)
    summary={}
    for name,ids in subsets(groups).items():
        masks=[labels[i] for i in ids]
        measures={}
        for key in METHODS:
            current=[fields[key][i] for i in ids]
            measures[key]=dict(**pixel_metrics(current,masks,ev),at70=at70(current,masks))
        summary[name]=measures
        print("metrics",name,[(k,round(100*v["pixel_ap"],4),round(100*v["pixel_f1"],4),
                                v["at70"]["fp"]) for k,v in measures.items()],flush=True)
    whole=image_metrics(rows,scores)
    old=read(archive)["metrics"][CERAMIC]["combined"]
    error=max(abs(v-{**summary["all"]["long"],**whole}[k]) for k,v in old.items())
    assert error<1e-6,error
    result=dict(config=cfg,groups=counts,summary=summary,whole=whole,records=records,
                seconds=monotonic()-start,peak_mib=torch.cuda.max_memory_allocated()/2**20,replay_error=error)
    write(target/"summary.json",result)
    print("COMPLETE",round(result["seconds"],1),error,flush=True)
