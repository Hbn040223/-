from pathlib import Path
import os,time
import argparse
parser=argparse.ArgumentParser(description="Compare optional operators on the verified development split")
parser.add_argument("root",type=Path)
parser.add_argument("paired",type=Path)
parser.add_argument("output",type=Path)
args=parser.parse_args()
V=args.root.resolve()
args.output.mkdir(exist_ok=False,parents=True)
from runtime_c import Runtime,setup
from operators_c import Candidate
from bench_c import sample
from diagnose_c import pr
import cv2,torch,json,numpy as np
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
from collections import deque
setup()
print('Loading')
rt=Runtime(V/'03_runs/bank',V/'03_runs/templates')
print('Ready')
data=V/'02_data/images'
dev=json.loads((V/'02_data/split.json').read_bytes())['development']
ordered=[json.loads(s)['path'] for s in args.paired.open()]
assert len(set(ordered))==1760 and sorted(ordered)==sorted(x['image'] for x in dev)
labels={x['image']:x for x in dev}
models={'base':rt,'triton':Candidate(rt,'triton'),'fp16':Candidate(rt,'fp16')}
def load(p):
 with Image.open(data/p) as f:im=f.convert('RGB')
 shape=(im.width,im.height)
 size=tuple(max(1,round(n*(512/max(shape)))) for n in shape)
 row=labels[p]
 mask=None
 if row['label']:
    mask=cv2.resize(cv2.imread(str(data/row['mask']),0),size,interpolation=cv2.INTER_NEAREST)>0
 return p,im,size,mask
def batches(paths,pool):
 q=deque()
 for p in paths:
    q.append(pool.submit(load,p))
    if len(q)>=5:yield q.popleft().result()
 while q:yield q.popleft().result()
out=(args.output/'approx.jsonl').open('x')
metrics={}
with ThreadPoolExecutor(2) as pool:
 for cat in sorted({x['category'] for x in dev}):
    group=[p for p in ordered if labels[p]['category']==cat]
    samples={k:([],[],[],[]) for k in models}
    for i,(path,im,size,mask) in enumerate(batches(group,pool)):
        if i==0:
            for model in models.values():sample(model,im,True,.5)
        order=list(models)
        j=(i+len(metrics))%3
        pair={k:sample(models[k],im,True,.5) for k in order[j:]+order[:j]}
        t,s,h,p=pair['base']
        item={'path':path}
        for k,(u,a,m,q) in pair.items():
            assert np.isfinite(m).all() and 0<=a<=1
            item[k]=[u,abs(a-s),float(np.max(np.abs(m-h))),p==q]
            heat=cv2.resize(m,size,interpolation=cv2.INTER_LINEAR)
            pos,neg,bad,good=samples[k]
            if mask is None:neg.append(heat.ravel());good.append(a)
            else:pos.append(heat[mask]);neg.append(heat[~mask]);bad.append(a)
        print(json.dumps(item),file=out,flush=True)
        del pair,h,m
    metrics[cat]={k:[*pr(pos,neg),*pr([bad],[good])] for k,(pos,neg,bad,good) in samples.items()}
    (args.output/'metrics.json').write_text(json.dumps(metrics,indent=2))
    print(cat,len(group),flush=True)
out.close()
for k in ('triton','fp16'):models[k].close()
print('DONE')
