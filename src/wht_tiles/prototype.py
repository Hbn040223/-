"""Share normal distances between similar DINOv2 reference patches, within each training class."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from torch.nn import functional as F
from calibration import SCALES,grids,moments,shrink,observe,retrieve,patch_distances

CLUSTERS=(128,256)
ITERATIONS=8


def spherical(x,k,seed,steps=ITERATIONS):
    """Cosine Lloyd iterations; fixed initial samples and bounded similarity workspace."""
    if not 0<k<=len(x):
        raise ValueError("Insufficient valid features")
    x=F.normalize(x.float(),dim=1)
    gen=torch.Generator().manual_seed(seed)
    centers=x[torch.randperm(len(x),generator=gen)[:k].to(x.device)]
    for step in range(steps+1):
        sums=torch.zeros_like(centers)
        labels=[]
        for block in x.split(4096):
            ids=(block@centers.T).argmax(1)
            labels.append(ids)
            if step<steps:
                w=block.new_zeros((len(block),k)).scatter_(1,ids[:,None],1.)
                sums.add_(w.T@block)
        if step<steps:
            centers=torch.where(sums.norm(dim=1,keepdim=True)>1e-6,F.normalize(sums,dim=1),centers)
    return torch.cat(labels)


def partition(bank,groups,k,seed):
    classes=sorted(set(groups))
    if len(classes)*k>32768:
        raise ValueError("Prototype index exceeds int16")
    ids=torch.full(bank.shape[:2],-1,device=bank.device,dtype=torch.int16)
    for i,c in enumerate(classes):
        members=[j for j,g in enumerate(groups) if g==c]
        selected=bank[members]
        valid=selected[:,:,-1]>-5
        rows=ids[members]
        # Four trailing position/bias channels are unrelated to appearance.
        rows[valid]=(i*k+spherical(selected[:,:,:-4][valid],k,seed+i)).short()
        ids[members]=rows
    return ids.flatten().cpu().numpy()


def support(x):
    q=np.percentile(x,[10,50,90])
    return dict(count=len(x),observed=int((x>0).sum()),at_least_8=int((x>=8).sum()),
                p10=float(q[0]),median=float(q[1]),p90=float(q[2]),maximum=int(x.max()))


def finalize_shared(store,pooled,ids,groups,k):
    gm,gv=moments(store.sum(0))
    assert (gm>0).all() and (gv>0).all()
    stride=len(store)//len(groups)
    pool=store.reshape(len(groups),stride,5).sum(1)
    table=np.empty((len(pooled),4),dtype=np.float32)
    details={}
    valid=ids>=0
    counts=pooled[:,0]
    for i,c in enumerate(sorted(set(groups))):
        members=[j for j,g in enumerate(groups) if g==c]
        prior=shrink(pool[members].sum(0)/stride,(gm,gv),32)
        sl=slice(i*k,(i+1)*k)
        mu,var=shrink(pooled[sl],prior,8)
        table[sl,:2]=mu
        table[sl,2:]=np.sqrt(var+.16*gv)
        mask=(ids>=i*k)&(ids<(i+1)*k)
        details[c]=dict(previous=support(store[mask,0]),shared=support(counts[ids[mask]]),
                        prototypes=support(counts[sl]))
    assert np.isfinite(table).all()
    meta=dict(previous=support(store[valid,0]),shared=support(counts[ids[valid]]),
              prototypes=support(counts),per_class=details,mean=gm.tolist(),sd=np.sqrt(gv).tolist())
    return dict(ids=torch.from_numpy(ids),values=torch.from_numpy(table).half(),
                mean=torch.tensor(gm,dtype=torch.float32),sd=torch.tensor(np.sqrt(gv),dtype=torch.float32)),meta


class Lookup:
    """Index by winning reference cell. No clustering or feature search at inference."""
    def __init__(self,ids,values):
        self.ids=ids
        self.values=values

    def __getitem__(self,cell):
        return self.values[self.ids[cell].long()]


def unpack(state):
    return {key:dict(table=Lookup(s["ids"],s["values"]),mean=s["mean"],sd=s["sd"])
            for key,s in state.items()}


def leave_out(store,cells,raw):
    """Subtract exactly this query image's votes, preserving query patch order."""
    index,inv=np.unique(cells,return_inverse=True)
    votes=np.zeros((len(index),5))
    observe(votes,inv.reshape(-1),raw)
    independent=store[index]-votes
    assert (independent[:,0]>=0).all()
    return independent[inv.reshape(-1)],votes.sum(0)


def diagnose(store,pooled,ids,groups,queries):
    """Leave each training image out of all moments, conditional on the frozen reference bank."""
    total=store.sum(0)
    stride=len(store)//len(groups)
    pool=store.reshape(len(groups),stride,5).sum(1)
    sums={c:pool[[i for i,g in enumerate(groups) if g==c]].sum(0) for c in set(groups)}
    errors=defaultdict(list)
    for c,cells,raw in queries:
        previous,own=leave_out(store,cells,raw)
        shared,_=leave_out(pooled,ids[cells],raw)
        prior=shrink((sums[c]-own)/stride,moments(total-own),32)
        pair=[]
        for independent in (previous,shared):
            mu,_=shrink(independent,prior,8)
            pair.append(np.abs(mu-raw.T).mean(0))
        errors[c].append(pair)
    return {c:dict(previous=a.tolist(),shared=b.tolist()) for c,v in errors.items()
            for a,b in [np.mean(v,axis=0)]}


def fit(model,data,folder):
    from tile_bank import template_id,read,digest,write
    import local_match as lm
    ref=model.detector.matcher
    files=sorted(data.glob("*/train/good/*.png"))
    order=read(Path("references.json"))
    assert len(files)==2252 and len(order)==len(ref.templates)==664
    tables=grids(model)
    accum=[np.zeros((refs.shape[0]*refs.shape[1],5),np.float64) for _,refs in tables]
    group_ids=defaultdict(list)
    self_ids=defaultdict(set)
    for i,(name,t) in enumerate(zip(order,ref.templates,strict=True)):
        group_ids[model.groups[i]].append(i)
        self_ids[template_id(t)].add(i)
    assert len(group_ids)==30
    start=perf_counter()
    assignments=[]
    pooled=[]
    for j,(_,bank) in enumerate(tables):
        k=CLUSTERS[j]
        assignments.append(partition(bank,model.groups,k,20261212+j*100))
        pooled.append(np.zeros((len(group_ids)*k,5),np.float64))
        print("clustered",SCALES[j],len(pooled[-1]),round(perf_counter()-start,1),flush=True)
    queries=[[] for _ in tables]
    coverage=set()
    records={}
    def decode(path):
        rgb=lm.read_rgb(path)
        return (template_id(lm.detail_template(rgb)),lm.prepare_rgb(rgb),lm.prepare_rgb(rgb,lm.FINE_SIDE))
    with ThreadPoolExecutor(3) as pool:
        for begin in range(0,len(files),6):
            batch=files[begin:begin+6]
            crops=list(pool.map(decode,batch))
            for idx,path in enumerate(batch):
                uid,small,large=crops[idx]
                c=path.parents[2].name
                row=records.setdefault(c,dict(images=0,excluded=0,references=len(group_ids[c])))
                row["images"]+=1
                exclude=self_ids.get(uid,set())
                coverage.update(exclude)
                row["excluded"]+=int(bool(exclude))
                for j,(pixels,(project,bank)) in enumerate(zip((small,large),tables,strict=True)):
                    desc,tokens=lm.embed(model.detector.encoder,pixels[None])
                    if j==0:
                        ids=retrieve(desc,ref.descriptions,group_ids[c],exclude)
                        assert not exclude.intersection(ids.tolist())
                    grid=(pixels.shape[0]//14,pixels.shape[1]//14)
                    raw,cell=patch_distances(tokens,grid,ids,project,bank)
                    cells=cell.cpu().numpy()
                    values=raw.cpu().numpy()
                    keys=assignments[j][cells]
                    assert (keys>=0).all()
                    observe(accum[j],cells,values)
                    observe(pooled[j],keys,values)
                    queries[j].append((c,cells,values))
                if (begin+idx+1)%100==0:
                    print("fit",begin+idx+1,"of",len(files),c,round(perf_counter()-start,1),flush=True)
    assert coverage==set(range(664)) and len(records)==30
    state,meta={},{}
    for j,key in enumerate(SCALES):
        state[key],meta[key]=finalize_shared(accum[j],pooled[j],assignments[j],model.groups,CLUSTERS[j])
        meta[key]["loo_mae"]=diagnose(accum[j],pooled[j],assignments[j],model.groups,queries[j])
        for c,detail in meta[key]["per_class"].items():
            assert detail["shared"]["maximum"]<=records[c]["images"]
    tmp=folder/"prototype.tmp"
    torch.save(state,tmp)
    dst=folder/"prototype.pt"
    tmp.replace(dst)
    info=dict(clusters=CLUSTERS,iterations=ITERATIONS,records=records,scales=meta,seconds=perf_counter()-start,sha=digest(dst),bytes=dst.stat().st_size,
              source=digest(folder/"prototype.py"),order=digest(Path("references.json")))
    write(folder/"fit.json",info)
    return info
