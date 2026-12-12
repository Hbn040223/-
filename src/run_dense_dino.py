"""Fit on train/good, choose on a fixed development subset, then score the holdout."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import time

import torch

from dense_dino import Dense, candidates
from gpu_blend import (Reference, digest, dino_encoder, inputs, load_rgb, metrics_keys,
                       options, pixel_pr, pr_metrics, resize, truth, write)
from omni_ad import training_images


def rank(s):
    return sha256(("dino45-v1/" + s).encode()).hexdigest()


def dev_subset(rows, cap):
    rows = sorted(rows, key=lambda r: rank(r["image"]))
    if len(rows) <= cap:
        return rows
    pos = [r for r in rows if r["label"]]
    neg = [r for r in rows if not r["label"]]
    k = max(1, cap - len(neg), round(cap * len(pos) / len(rows)))
    k = min(k, len(pos), cap - int(bool(neg)))
    return pos[:k] + neg[:cap-k]


def select(metrics):
    best = max(metrics, key=lambda k: metrics[k]["pixel_ap"])
    if metrics[best]["pixel_ap"] - metrics["reference"]["pixel_ap"] < .01:
        return "reference"
    return best


def fetch(paths):
    # Bound the number of decoded images kept in RAM.
    with ThreadPoolExecutor(max_workers=2) as pool:
        for i in range(0, len(paths), 4):
            yield from pool.map(load_rgb, paths[i:i+4])


def evaluate(ref, dense, ev, data, rows, chosen=None):
    from sklearn.metrics import precision_recall_curve
    masks, maps, scores = [], defaultdict(list), []
    for row, im in zip(rows, fetch([data / r["image"] for r in rows])):
        score, base = ref.predict(im)
        assert base.shape == (im.height, im.width)
        outputs = candidates(base, *dense.predict(im)) if chosen != "reference" else {"reference":base}
        mask = truth(ev, data, row, base.shape)
        masks.append(mask)
        scores.append(score)
        for key, value in outputs.items():
            if chosen is None or key in ("reference", chosen):
                maps[key].append(resize(ev, value, mask.shape))
    assert len(masks) == len(rows)
    metrics = {k:pixel_pr(masks, v) for k,v in maps.items()}
    if chosen is not None:
        ap, f1 = pr_metrics([r["label"] for r in rows], scores, precision_recall_curve)
        for result in metrics.values():
            result.update(image_ap=ap, image_f1=f1)
    return metrics


@torch.inference_mode()
def main():
    p = options()
    p.set_defaults(out=Path("dense_v1"))
    p.add_argument("--edge", type=int, default=784)
    p.add_argument("--normals", type=int, default=16)
    p.add_argument("--dev-cap", type=int, default=20)
    args = p.parse_args()
    bundle, groups, data, ev = inputs(args)
    args.out.mkdir(exist_ok=True, parents=True)
    encoder = dino_encoder(bundle, args.edge, args.device)
    spec = dict(edge=args.edge, normals=args.normals, cap=args.dev_cap, device=args.device,
                split=bundle["split"], bundle=digest(args.bundle),
                source={f:digest(Path(__file__).with_name(f)) for f in
                        ("run_dense_dino.py","gpu_blend.py","dense_dino.py","dino_patch_encoder.py")})
    results = {}
    for n, (cat, held) in enumerate(sorted(groups["holdout"].items(), key=lambda x:len(x[1])),1):
        dev = dev_subset(groups["development"][cat], args.dev_cap)
        paths = sorted(training_images(data, cat), key=lambda x: rank(x.name))[:args.normals]
        assert not ({r["image"] for r in dev} & {r["image"] for r in held})
        locked, output = [args.out/(cat+suffix) for suffix in (".selection.json",".json")]
        start = time.perf_counter()
        info = dict(config=spec, train=[x.name for x in paths], dev=[x["image"] for x in dev])
        if locked.exists():
            saved = json.loads(locked.read_text(encoding="utf-8"))
            assert all(saved[k]==v for k,v in info.items())
            info = saved
        if not output.exists():
            print("start", n, cat, len(paths), len(dev), len(held), flush=True)
            ref = Reference(bundle, cat, args.device)
            dense = Dense(encoder)
            if info.get("selected") != "reference":
                dense.fit(fetch(paths))
            if not locked.exists():
                scores = evaluate(ref, dense, ev, data, dev)
                info.update(development=scores, selected=select(scores), patches=len(dense.bank))
                write(locked,info)
            print("locked",cat,info["selected"],round(time.perf_counter()-start,1),flush=True)
            metrics = evaluate(ref, dense, ev, data, held, info["selected"])
            write(output,dict(**info,holdout=metrics,images=len(held),seconds=time.perf_counter()-start))
            del ref, dense
        rec = json.loads(output.read_text(encoding="utf-8"))
        assert locked.exists() and all(rec[k]==v for k,v in info.items()) and rec["images"]==len(held)
        results[cat] = rec
        print("done",n,cat,*(round(rec["holdout"][k]["pixel_ap"]*100,3)
                             for k in ("reference",rec["selected"])),round(rec["seconds"],1),flush=True)
    macro = {method:{k:mean(r["holdout"][r["selected"] if method=="selected" else "reference"][k]
                            for r in results.values()) for k in metrics_keys()}
             for method in ("reference","selected")}
    report = dict(config=spec, categories=results, macro=macro, images=sum(x["images"] for x in results.values()),
                  development=sum(len(x["dev"]) for x in results.values()),
                  peak_mib=torch.cuda.max_memory_allocated()/2**20 if args.device=="cuda" else None)
    write(args.out / "summary.json", report)
    print("final", macro, flush=True)


if __name__ == "__main__":
    main()
