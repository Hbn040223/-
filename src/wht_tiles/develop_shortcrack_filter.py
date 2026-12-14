"""Compare ceramic shape weights on development heatmaps and freeze the selected candidate."""
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from heatmap_analysis import ROOT, RUN, SPLIT, digest, ev, load, read, rgb, write
from report_shortcrack import native_grid
from shortcrack import protect_grid as original_protection
from shortcrack_filter import protect_grid
from shortcrack_metrics import at70, group_mask, single_ap, subsets

HERE = RUN.parent / "wht_shortcrack_validation_v1"
SCRIPTS = ("run_shortcrack_validation.py", "validate_shortcrack.py", "shortcrack_filter.py")
RECIPES = {"length": (True,False), "bend": (False,True), "shape": (True,True)}


def score(fields, masks, groups, threshold):
    by_group = {}
    for name,ids in subsets(groups).items():
        by_group[name] = single_ap(np.stack([fields[i] for i in ids]),
                                   np.stack([masks[i] for i in ids]))
    fixed = {}
    for name in Counter(groups):
        active = np.stack([field>=threshold for field,group in zip(fields,groups,strict=True) if group==name])
        labels = np.stack([mask for mask,group in zip(masks,groups,strict=True) if group==name])
        tp = (active & labels).sum(axis=(1,2))
        fp = (active & ~labels).sum(axis=(1,2))
        fixed[name] = dict(tp=int(tp.sum()),fp=int(fp.sum()),hit_images=int((tp>0).sum()),
                           false_positive_images=int((fp>0).sum()),area=int(labels.sum()))
    return dict(ap=by_group,fixed=fixed)


def development():
    groups,masks,axial = [],[],[]
    results = {name:[] for name in ("short", *RECIPES)}
    records = []
    for phase in ("pilot","extra"):
        info,base,_,_,labels = load(phase,1)
        for path,field,mask in zip(info["paths"],base,labels,strict=True):
            image = rgb(path)
            axial_map,short_map,shape = protect_grid(field,image,compare=True)
            assert np.array_equal(short_map,original_protection(field,image))
            group = group_mask(mask)
            groups.append(group)
            masks.append(mask)
            shape_maps = {
                "short":short_map, "shape":shape,
                **{name:protect_grid(field,image,length=length,bend=bend)
                   for name,(length,bend) in RECIPES.items() if name!="shape"},
            }
            size = image.shape[1::-1]
            a = native_grid(axial_map,size)
            axial.append(a)
            rec = dict(group=group,area=int(mask.sum()),phase=phase,image=Path(path).name,changed={})
            for name,value in shape_maps.items():
                rec["changed"][name] = not np.array_equal(value,short_map)
                results[name].append(a if np.array_equal(value,axial_map) else native_grid(value,size))
            records.append(rec)

    threshold = at70(axial,masks)["threshold"]
    previous = read(ROOT / "reports/wht-shortcrack" / "summary.json")
    assert dict(Counter(groups))==previous["groups"]
    assert threshold==read(ROOT / "reports/wht-shortcrack" / "fixed.json")["threshold"]
    results = {k:score(v,masks,groups,threshold) for k,v in results.items()}
    for group,value in results["short"]["ap"].items():
        assert abs(previous["summary"][group]["protected"]["pixel_ap"]-value)<1.e-4
    for name,start in results.items():
        start["changes"] = dict(Counter(r["group"] for r in records if r["changed"][name]))
    obj = dict(groups=dict(Counter(groups)),threshold=threshold,metrics=results,records=records)
    HERE.mkdir(exist_ok=True)
    write(HERE / "development.json",obj)
    return obj


def freeze(data):
    old = data["metrics"]["short"]
    eligible = []
    for name in RECIPES:
        new = data["metrics"][name]
        if new["changes"].get("long",0) or new["changes"].get("middle",0):
            continue
        if new["ap"]["micro"]+1.e-9<old["ap"]["micro"] or new["ap"]["all"]+1.e-9<old["ap"]["all"]:
            continue
        if new["fixed"]["micro"]["tp"]<old["fixed"]["micro"]["tp"]:
            continue
        if new["fixed"]["normal"]["false_positive_images"]>=old["fixed"]["normal"]["false_positive_images"]:
            continue
        eligible.append(name)
    winner = min(eligible,key=lambda k:(
        data["metrics"][k]["fixed"]["normal"]["false_positive_images"],
        -data["metrics"][k]["ap"]["micro"],
    ),default="short")
    cfg = dict(split=digest(SPLIT),recipe=digest(ROOT/"reports/wht-surface-60/frozen.json"),
               parent=digest(ROOT/"reports/wht-shortcrack/summary.json"),threshold=data["threshold"],
               choice=winner,parameters=dict(zip(("length","bend"),RECIPES.get(winner,(False,False)))),
               development=digest(HERE/"development.json"),
               code={name:digest(Path(__file__).with_name(name)) for name in SCRIPTS})
    write(HERE/"frozen.json",cfg)
    return cfg


if __name__=="__main__":
    result = development()
    for name,data in result["metrics"].items():
        print(name,{k:round(100*v,4) for k,v in data["ap"].items()},data["fixed"]["normal"],
              data["fixed"]["micro"],data["changes"],flush=True)
    print("choice",freeze(result)["choice"],flush=True)
