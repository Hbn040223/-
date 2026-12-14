"""Measure paired maps on development data, including spatial errors at 70% recall."""
from pathlib import Path
from collections import Counter
import argparse
import os
import sys
import time
import cv2
import numpy as np

TARGET = Path.cwd()
BASE = TARGET.parent/"wht_tiles_55_v1"
sys.path[:0] = [str(TARGET),str(TARGET.parent/"wht_stable60_v1"),str(BASE)]
os.chdir(BASE)
from tile_bank import PROJECT, DATA, digest, read, write
from stability_study import ev, pixel_metrics, image_metrics
from match8_maps import PRODUCTS, METHODS
from shortcrack_metrics import single_ap, at70


def diagnostics(fields,masks):
    point = at70(fields,masks)
    near = border = misses = 0
    sizes = np.zeros((3,2),dtype=np.int64)
    for field,mask in zip(fields,masks,strict=True):
        out = field>=point["threshold"]
        if not mask.any():
            continue
        fp = out & ~mask
        dilation = cv2.dilate(mask.astype("u1"),np.ones((7,7),"u1")).astype(bool)
        near += int((fp & dilation).sum())
        border += int(fp.sum()-fp[10:-10,10:-10].sum())
        misses += int(not (mask & out).any())
        n,index,stats,_ = cv2.connectedComponentsWithStats(mask.astype("u1"),connectivity=8)
        areas = stats[1:,cv2.CC_STAT_AREA]
        hits = np.bincount(index[out],minlength=n)[1:]
        for j,selected in enumerate((areas<=64,(areas>64)&(areas<=1024),areas>1024)):
            sizes[j,0] += int(hits[selected].sum())
            sizes[j,1] += int(areas[selected].sum())
    return dict(**point,near=near,border=border,missed_images=misses,size_hits=sizes.tolist())


def read_maps(ids,rows):
    masks,scores,rates = [],[],[]
    maps = {name:[] for name in METHODS}
    for index,row in zip(ids,rows,strict=True):
        with np.load(TARGET/f"{index:03d}.npz",allow_pickle=False) as data:
            assert int(data["index"]) == index
            scores.append(float(data["score"]))
            rates.append(data["rates"])
            for key in METHODS:
                maps[key].append(data[key])
        shape = maps["baseline"][-1].shape
        mask = np.zeros(shape,bool)
        if row["label"]:
            mask = ev._resize_mask(ev.load_gt_mask(str(DATA/row["mask"])),*shape).astype(bool)
        masks.append(mask)
    return maps,masks,scores,rates


def evaluate(rows,ids,phase,product):
    maps,masks,scores,rates = read_maps(ids,rows)
    whole = image_metrics(rows,scores)
    metrics = {}
    for key,fields in maps.items():
        metrics[key] = dict(**pixel_metrics(fields,masks,ev),point=diagnostics(fields,masks))
    if phase=="full":
        old = read(TARGET.parent/"wht_global30_v4/development"/(product+".json"))
        current = {**metrics["baseline"],**whole}
        errors = {k:abs(v-current[k]) for k,v in old["metrics"]["previous"].items()}
        assert errors["pixel_ap"]<1.e-4 and errors["image_ap"]<1.e-6,errors
    else:
        errors = None
    records = []
    for j,(row,index,mask) in enumerate(zip(rows,ids,masks,strict=True)):
        scores = {k:single_ap(fields[j],mask) for k,fields in maps.items()}
        background = (~mask)&(maps["baseline"][j]>=metrics["baseline"]["point"]["threshold"])
        records.append(dict(index=index,area=int(mask.sum()),ap=scores,defect=row["defect"],
                            fp=int(background.sum())))
    return dict(count=len(ids),whole=whole,metrics=metrics,rate=np.mean(rates,axis=0).tolist(),
                defects=dict(Counter(r["defect"] for r in rows)),errors=errors,records=records)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase",choices=["pilot","full"])
    phase = parser.parse_args().phase
    cv2.setNumThreads(1)
    manifest = read(TARGET/"manifest.json")
    split = PROJECT/"项目记录/第二阶段/验证划分.json"
    assert digest(split)==manifest["config"]["split"]
    dev = {r["image"]:r for r in read(split)["development"]}
    paths = manifest["paths"][:60 if phase=="pilot" else 376]
    assert len(paths)==len(set(paths)) and set(paths)<=set(dev)
    result = {}
    for product in ("iron_lattice","wafer2","chip1"):
        ids = [i for i,p in enumerate(paths) if dev[p]["category"]==product]
        rows = [dev[paths[i]] for i in ids]
        assert len(ids)==(20 if phase=="pilot" else sum(r["category"]==product for r in dev.values()))
        for index in ids:
            while not (TARGET/f"{index:03d}.npz").exists():
                if "Traceback" in (TARGET/"run.log").read_text():
                    raise RuntimeError("GPU run failed")
                time.sleep(3)
        print("scoring",phase,product,flush=True)
        record = evaluate(rows,ids,phase,product)
        result[product] = record
        print(product,record["count"],[(k,round(v["pixel_ap"]*100,3),v["point"]["fp"])
                                      for k,v in record["metrics"].items()],flush=True)
        write(TARGET/(phase+"_"+product+".json"),record)
    write(TARGET/(phase+".json"),dict(config=manifest["config"],products=result,
          scorer=digest(Path(__file__)),helpers=digest(TARGET/"shortcrack_metrics.py")))
    print("COMPLETE",phase,flush=True)


if __name__ == "__main__":
    main()
