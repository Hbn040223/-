"""Audit a targeted short-crack repair on archived ceramic model grids."""
import argparse
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from heatmap_analysis import ROOT, RUN, SPLIT, DATA, read, load, digest, rgb, ev, write
from crack_bridge import bridge_grid, connected_traces
from shortcrack_filter import shape_weights
from shortcrack_metrics import group_mask, single_ap, subsets
from structure_refine import CERAMIC
from report_shortcrack import native_grid
from evaluate_full import pixel_metrics

HERE = RUN.parent / "wht_crack_bridge_v1"
OUT = ROOT / "reports/wht-crack-bridge"
PREVIOUS = ROOT / "reports/wht-shortcrack"
CUTOFF = read(PREVIOUS / "fixed.json")["threshold"]
METHODS = ("short", "paired", "guarded")


def train_check():
    paths = sorted((DATA / CERAMIC / "train/good").glob("*.png"))
    assert len(paths) == 144
    counts = Counter()
    for path in paths:
        image = rgb(path)
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        gray = cv2.resize(gray, (1536,1320), interpolation=cv2.INTER_AREA)
        traces = connected_traces(gray)
        if traces.any():
            counts["paired"] += 1
            passed = (traces > 0) & (shape_weights(traces, length=False) == 1.)
            counts["guarded"] += int(passed.any())
    return dict(images=len(paths), paired=counts["paired"], guarded=counts["guarded"])


def samples(phase):
    if phase == "development":
        for batch in ("pilot","extra"):
            info, grids, _, _, masks = load(batch,1)
            yield from zip(info["paths"],grids,masks,strict=True)
        return
    info = read(HERE / "grids.json")
    file = HERE / "grids.npy"
    assert digest(file) == info["sha"]
    assert info["code"] == digest(Path(__file__).with_name("export_crack_grids.py"))
    assert info["recipe"] == digest(ROOT/"reports/wht-surface-60/frozen.json")
    assert info["split"] == digest(SPLIT)
    split = read(SPLIT)
    rows = [row for row in split["holdout"] if row["category"] == CERAMIC]
    assert info["paths"] == [row["image"] for row in rows]
    assert set(info["paths"]).isdisjoint(row["image"] for row in split["development"])
    for row, grid in zip(rows,np.load(file,allow_pickle=False),strict=True):
        mask = np.zeros_like(grid,dtype=bool)
        if row["label"]:
            mask = ev._resize_mask(ev.load_gt_mask(str(DATA / row["mask"])),*grid.shape).astype(bool)
        yield row["image"],grid,mask


def statistics(records, method):
    totals = {}
    for group in Counter(row["group"] for row in records):
        values = [row[method] for row in records if row["group"] == group]
        totals[group] = dict(tp=sum(v["tp"] for v in values),fp=sum(v["fp"] for v in values),
                             hits=sum(v["tp"]>0 for v in values),
                             alarms=sum(v["fp"]>0 for v in values),
                             changed=sum(v["changed"] for v in values))
    return totals


def evaluate(phase):
    records, masks, groups = [], [], []
    fields = {key:[] for key in METHODS}
    for path,field,mask in samples(phase):
        image = rgb(path)
        grids = bridge_grid(field,image,compare=True)
        if not np.array_equal(grids[0],grids[1]):
            assert np.array_equal(grids[2],bridge_grid(field,image))
        group = group_mask(mask)
        row = dict(image=Path(path).name, group=group, area=int(mask.sum()))
        masks.append(mask)
        groups.append(group)
        for key,grid in zip(METHODS,grids,strict=True):
            changed = not np.array_equal(grid,grids[0])
            if key == "short" or changed:
                values = native_grid(grid,image.shape[1::-1])
            else:
                values = fields["short"][-1]
            fields[key].append(values)
            fired = values >= CUTOFF
            row[key] = dict(tp=int((fired & mask).sum()),fp=int((fired & ~mask).sum()),
                            changed=changed,ap=single_ap(values,mask))
        records.append(row)
        if len(records)%20 == 0:
            print(phase,len(records),flush=True)
    assert len(records) == (113 if phase=="development" else 29)
    result = dict(code=digest(Path(__file__).with_name("crack_bridge.py")), threshold=CUTOFF,
                  split=digest(SPLIT),groups=dict(Counter(groups)),records=records,metrics={})
    if phase == "development":
        archive = read(PREVIOUS/"summary.json")
        previous_key = "protected"
    else:
        archive = read(ROOT/"reports/wht-shortcrack-validation/summary.json")
        previous_key = "short"
        result["grid_sha"] = digest(HERE/"grids.npy")
        for row,earlier in zip(records,archive["records"],strict=True):
            assert row["group"] == earlier["group"] and row["area"]==earlier["area"]
            assert all(row["short"][key]==earlier["short"][key] for key in ("tp","fp","ap"))
    assert archive["groups"]==result["groups"]
    for name,ids in subsets(groups).items():
        labels = [masks[i] for i in ids]
        result["metrics"][name] = {}
        for key in METHODS:
            if key != "short" and not any(records[i][key]["changed"] for i in ids):
                metrics = result["metrics"][name]["short"]
            else:
                selected = [fields[key][i] for i in ids]
                metrics = pixel_metrics(selected,labels,ev)
            result["metrics"][name][key] = metrics
        error = abs(result["metrics"][name]["short"]["pixel_ap"] -
                    archive["summary"][name][previous_key]["pixel_ap"])
        assert error < (1.e-4 if phase=="development" else 1.e-9),error
        print(name,[round(result["metrics"][name][m]["pixel_ap"]*100,5) for m in METHODS],flush=True)
    result["fixed"] = {method:statistics(records,method) for method in METHODS}
    for r in records:
        if r["paired"]["changed"] or (phase=="holdout" and r["group"]=="micro"):
            print(r)
    print(result["fixed"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase",choices=("development","holdout"))
    phase = parser.parse_args().phase
    if phase == "holdout":
        assert read(OUT/"development.json")["code"] == digest(Path(__file__).with_name("crack_bridge.py"))
    result = evaluate(phase)
    if phase == "development":
        result["train_candidates"] = train_check()
        print(result["train_candidates"])
    write(OUT/(phase+".json"),result)
