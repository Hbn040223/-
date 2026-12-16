"""Internal 512px diagnostics. No official scorer, no holdout and no selection on filenames."""
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent/'src/wht_tiles'))
from diagnose_c import pr


class RegionCurve:
    """Region-weighted overlap on a 65536-bin threshold grid, 8-connected defects."""
    def __init__(self):
        self.background = np.zeros(65536, dtype=np.int64)
        self.regions = np.zeros(65536, dtype=np.float64)

    def update(self, heat, mask):
        values = np.rint(heat * 65535).astype(np.int32)
        self.background += np.bincount(values[~mask], minlength=65536)
        if mask.any():
            _, components = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
            ids = components[mask]
            weights = 1.0/np.bincount(ids)[ids]
            self.regions += np.bincount(values[mask], weights, minlength=65536)

    def area(self, limit=.3):
        x = np.r_[0., self.background[::-1].cumsum()/self.background.sum()]
        y = np.r_[0., self.regions[::-1].cumsum()/self.regions.sum()]
        i = np.searchsorted(x, limit, side='right')
        return float(np.trapz(np.r_[y[:i], np.interp(limit,x,y)], np.r_[x[:i], limit])/limit)


def assess(rows, data, pred, entries, names):
    pos, neg, good, bad = [], [], [], []
    weighted_pos, weighted_neg = [], []
    curve = RegionCurve()
    for i, row in rows:
        name = names[i]
        result = entries['test/'+name]
        score = result['anomaly_score']
        heat = np.load(pred/result['anomaly_map'], mmap_mode='r', allow_pickle=False)
        size = tuple(max(1, round(n*512/max(heat.shape))) for n in heat.shape[::-1])
        heat = cv2.resize(heat, size, interpolation=cv2.INTER_LINEAR)
        mask = np.zeros(heat.shape, dtype=bool)
        if row['label']:
            raw = cv2.imread(str(data/row['mask']), 0)
            if raw is None or not raw.any():
                raise ValueError(row['mask'])
            mask = cv2.resize(raw, size, interpolation=cv2.INTER_NEAREST)>0
            bad.append(score)
            pos.append(heat[mask])
            weighted_pos.append(pos[-1]*np.float32(np.sqrt(score)))
        else:
            good.append(score)
        neg.append(heat[~mask])
        weighted_neg.append(neg[-1]*np.float32(np.sqrt(score)))
        curve.update(heat, mask)
    ap, f1 = pr(pos,neg)
    iap, if1 = pr([bad],[good])
    wap, wf1 = pr(weighted_pos, weighted_neg)
    return dict(pixel_ap=ap, pixel_f1=f1, image_ap=iap, image_f1=if1, aupro30=curve.area(),
                score_weighted_ap=wap, score_weighted_f1=wf1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('data_root', type=Path)
    p.add_argument('input', type=Path)
    p.add_argument('out', type=Path)
    args = p.parse_args()
    cv2.setNumThreads(1)
    rows = json.loads((args.data_root/'split.json').read_bytes())['development']
    pred = args.input/'pred'
    entries = json.loads((pred/'pred.json').read_bytes())
    names = [f'{i:04d}.png' for i in range(len(rows))]
    if set(entries) != {'test/'+n for n in names}:
        raise ValueError('Unexpected ID set')
    for row, name in zip(rows,names):
        if not (args.input/'images'/name).samefile(args.data_root/'images'/row['image']):
            raise ValueError('Image manifest mismatch')
    output = {}
    for cat in sorted({r['category'] for r in rows}):
        subset = [(i,r) for i,r in enumerate(rows) if r['category']==cat]
        output[cat] = assess(subset, args.data_root/'images', pred, entries, names)
        print(cat, output[cat], flush=True)
    macro = {k:float(np.mean([v[k] for v in output.values()])) for k in next(iter(output.values()))}
    args.out.write_text(json.dumps(dict(macro=macro, products=output), indent=2, allow_nan=False))
    print(macro)


if __name__ == '__main__':
    main()
