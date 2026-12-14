"""Evaluate the frozen ceramic candidate on the existing 29-image holdout slice."""
from collections import Counter
from time import monotonic

import numpy as np
import torch

from tile_bank import DATA, PROJECT, SPLIT_HASH, digest, read, write
from stability_study import truth, fetch, ev, pixel_metrics, image_metrics
from focus_maps import normal_prints
from structure_refine import CERAMIC
from shortcrack_metrics import at70, group_mask, single_ap, subsets
from shortcrack_filter import predict

METHODS = ("raw", "axial", "short", "filtered")


def measurements(field, mask, threshold):
    fired = field >= threshold
    return {
        "tp": int(np.count_nonzero(fired & mask)),
        "fp": int(np.count_nonzero(fired & ~mask)),
    }


@torch.inference_mode()
def run(target, surface, model):
    split_path = PROJECT / "项目记录/第二阶段/验证划分.json"
    frozen_path = target / "frozen.json"
    frozen = read(frozen_path)
    assert digest(split_path) == SPLIT_HASH == frozen["split"]
    assert digest(surface / "frozen.json") == frozen["recipe"]
    assert digest(target.parent / "wht_shortcrack_v1" / "summary.json") == frozen["parent"]
    for name, expected in frozen["code"].items():
        assert digest(target / name) == expected, name
    split = read(split_path)
    rows = [row for row in split["holdout"] if row["category"] == CERAMIC]
    paths = [row["image"] for row in rows]
    assert len(paths) == len(set(paths)) == 29
    assert set(paths).isdisjoint(row["image"] for row in split["development"])
    old = read(target.parent / "wht_global30_v4" / "holdout" / (CERAMIC+".json"))
    assert paths==old["paths"] and len(old["scores"])==len(old["routes"])==len(rows)
    recipe = read(surface / "frozen.json")["recipe"]
    templates = normal_prints(DATA)

    fields = {key: [] for key in METHODS}
    masks, groups, scores, routes, records = [], [], [], [], []
    threshold = frozen["threshold"]
    start = monotonic()
    for i, (row,image) in enumerate(zip(rows,fetch(rows),strict=True)):
        score,route,maps = predict(model,image,recipe,templates,compare=True,**frozen["parameters"])
        assert abs(score-old["scores"][i])<1.e-6 and route==old["routes"][i]
        changed = not np.array_equal(maps["short"],maps["filtered"])
        if changed or i==0:
            single_score,single_map = predict(model,image,recipe,templates,**frozen["parameters"])
            assert single_score==score and np.array_equal(single_map,maps["filtered"])
            del single_map
        mask = truth(row,image.size)
        group = group_mask(mask)
        masks.append(mask)
        groups.append(group)
        scores.append(score)
        routes.append(route)
        record = dict(index=i, group=group, area=int(mask.sum()), changed=changed,
                      long_preserved=np.array_equal(maps["axial"],maps["filtered"]))
        for key in METHODS:
            native = maps[key]
            assert native.shape==image.size[::-1] and np.isfinite(native).all()
            assert 0<=native.min()<=native.max()<=1
            field = ev._resize_amap(native,*mask.shape)
            fields[key].append(field)
            record[key] = dict(ap=single_ap(field,mask), **measurements(field,mask,threshold))
        records.append(record)
        del maps,native
        if (i+1)%5==0 or i+1==len(rows):
            print("replayed",i+1,len(rows),round(monotonic()-start,1),flush=True)

    summary = {}
    for group,ids in subsets(groups).items():
        labels = [masks[i] for i in ids]
        if not any(m.any() for m in labels):
            continue
        summary[group] = {}
        for key in METHODS:
            values = [fields[key][i] for i in ids]
            summary[group][key] = dict(**pixel_metrics(values, labels, ev),at70=at70(values,labels))
        print(group,{k:round(100*v["pixel_ap"],5) for k,v in summary[group].items()},flush=True)
    whole = image_metrics(rows,scores)
    error = max(abs(v-{**summary["all"]["raw"],**whole}[k]) for k,v in old["metrics"]["previous"].items())
    assert error<1e-6,error
    result = dict(frozen=digest(frozen_path), phase="holdout", groups=dict(Counter(groups)),
                  routed_to_ceramic=routes.count(CERAMIC), summary=summary, whole=whole,
                  records=records, reference_error=error)
    write(target / "summary.json",result)
    print("COMPLETE",round(monotonic()-start,1),flush=True)
