"""Paired server benchmark. Holdout is never opened. Run from the repository root."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
import json
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent/'src/wht_tiles'))
from runtime_c import Runtime, setup
from operators_c import Candidate
from bench_c import sample


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    root = args.root
    split = json.loads((root/'02_data/split.json').read_bytes())
    rows = split['development']
    paths = {x['image'] for x in rows}
    if len(paths) != len(rows) or paths.intersection(x['image'] for x in split['holdout']):
        raise ValueError('Split mismatch')
    setup()
    rt = Runtime(root/'03_runs/bank', root/'03_runs/templates')
    seen = set()

    def read(row):
        with Image.open(root/'02_data/images'/row['image']) as f:
            return f.convert('RGB')

    with ExitStack() as stack:
        out = stack.enter_context(args.out.open('x'))
        models = [Candidate(rt, mode) for mode in ('triton','pipeline')]
        for model in models:
            stack.callback(model.close)
        pool = stack.enter_context(ThreadPoolExecutor(2))
        for start in range(0, len(rows), 6):
            for j, image in enumerate(pool.map(read, rows[start:start+6])):
                i = start+j
                row = rows[i]
                if row['category'] not in seen:
                    print(i, row['category'], flush=True)
                    seen.add(row['category'])
                    for model in models:
                        sample(model, image, True, .5)
                pair = {k:sample(models[k], image, True, .5) for k in (i%2, 1-i%2)}
                t,s,h,p = pair[0]
                u,a,m,q = pair[1]
                if not np.isfinite(m).all() or not 0 <= a <= 1:
                    raise ValueError(row)
                print(json.dumps(dict(category=row['category'], triton=t, pipeline=u,
                                      score=abs(s-a), heat=float(np.abs(h-m).max()),
                                      contours=p==q)), file=out, flush=True)
                del pair,h,m


if __name__ == '__main__':
    main()
