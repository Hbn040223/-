"""Paired comparison with the previous fast implementation, development split only."""
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import deque
import numpy as np
from PIL import Image
from operators_c import Candidate
from bench_c import sample
from tile_bank import read,digest
from runtime_c import Runtime,setup
from rebuild_c import VENDOR


def compare(rt, root, output):
    data=root/'02_data/images'
    split=read(root/'02_data/split.json')
    paths=read(VENDOR/'development.json')
    if len(set(paths))!=1760 or sorted(paths)!=sorted(x['image'] for x in split['development']):
        raise ValueError('Development set mismatch')
    if set(paths).intersection(x['image'] for x in split['holdout']):
        raise ValueError('Overlapping split')
    if not isinstance(output,Path):
        output=Path(output)
    output.mkdir(exist_ok=False)
    manifest={p.name:digest(p) for p in Path(__file__).parent.glob('*.py')}
    (output/'source.json').write_text(json.dumps(manifest,indent=2))
    candidate=Candidate(rt)
    def load(path):
        with Image.open(data/path) as f:
            return f.convert('RGB')
    def prefetch(pool):
        queue=deque()
        for path in paths:
            queue.append((path,pool.submit(load,path)))
            if len(queue)>=6:
                yield queue.popleft()
        yield from queue
    seen=set()
    try:
        with (output/'pairs.jsonl').open('x') as log,ThreadPoolExecutor(2) as pool:
            for i,(path,task) in enumerate(prefetch(pool)):
                cat=path.split('/')[0]
                im=task.result()
                if cat not in seen:
                    seen.add(cat)
                    print(i,cat,flush=True)
                    for obj in (rt,candidate,rt,candidate):
                        sample(obj,im,True,.5)
                order=(i%2,1-i%2)
                pair={j:sample((rt,candidate)[j],im,True,.5) for j in order}
                t,s,h,p=pair[0]
                u,a,m,q=pair[1]
                if not (np.isfinite(m).all() and 0<=a<=1 and m.shape==(im.height,im.width)):
                    raise ValueError(path)
                row=dict(path=path,base=t,exact=u,score=a,score_delta=abs(s-a),
                         delta=float(np.max(np.abs(h-m))),contours=p==q,first=order[0])
                print(json.dumps(row),file=log,flush=True)
                del pair,h,m
    finally:
        candidate.close()


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    setup()
    compare(Runtime(args.root/'03_runs/bank',args.root/'03_runs/templates'),args.root,args.output)
