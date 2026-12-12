"""Leave-one-image-out calibration for wCoat's nearest and robust patch distances."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
import math
import numpy as np
import torch
from torch.nn import functional as F

MODES=("A","B","C","D")
SCALES=("coarse","fine")


def patch_distances(tokens,grid,ids,proj,refs):
    """Return the original top-1 and top-3-mean distances, and the winning bank cell."""
    import local_match as lm
    keys=refs.index_select(0,ids).float()
    xy=lm.coordinates(grid,tokens.device)
    x=F.normalize(tokens[0]@proj,dim=-1)
    query=torch.cat((x,xy*math.sqrt(2*lm.POSITION_COST),torch.zeros_like(xy[:,:1]),
                     torch.ones_like(xy[:,:1])),1)
    flat=keys.flatten(0,1).T
    best,loc=[],[]
    for q in query.split(768):
        dots=(q@flat).view(len(q),len(ids),-1)
        values,where=dots.max(-1)
        best.append(values)
        loc.append(where)
    dist=1+lm.POSITION_COST*xy.square().sum(1,keepdim=True)-torch.cat(best)
    values,rank=dist.topk(min(3,len(ids)),dim=1,largest=False)
    col=rank[:,0]
    token=torch.cat(loc).gather(1,col[:,None]).flatten()
    cell=ids[col]*refs.shape[1]+token
    raw=torch.stack((values[:,0],values.mean(1))).mul(.5).clamp_(0,1)
    return raw,cell


def retrieve(desc,descriptions,indices,exclude=()):
    import local_match as lm
    allowed=[i for i in indices if i not in exclude]
    if not allowed:
        raise ValueError("No independent reference available")
    ids=torch.as_tensor(allowed,device=desc.device)
    sim=(desc@descriptions.T)[0][ids]
    return ids[sim.topk(min(lm.NEIGHBORS,len(allowed))).indices]


def observe(store,cell,dist):
    """Each query image contributes at most one value per winning reference patch."""
    key,inv=np.unique(cell,return_inverse=True)
    inv=inv.reshape(-1)
    counts=np.bincount(inv)
    x=np.stack([np.bincount(inv,weights=v)/counts for v in dist],axis=1)
    store[key,0]+=1
    store[key,1:3]+=x
    store[key,3:5]+=x*x


def moments(sums):
    n=sums[...,0:1]
    m=sums[...,1:3]/np.maximum(n,1)
    return m,np.maximum(0,sums[...,3:5]/np.maximum(n,1)-m*m)


def shrink(sums,prior,k):
    """Mix first and second moments, including the between-means variance term."""
    n=sums[...,0:1]
    mu,var=moments(sums)
    pm,pv=prior
    w=n/(n+k)
    return w*mu+(1-w)*pm,w*var+(1-w)*pv+w*(1-w)*(mu-pm)**2


def finalize(store,groups,stride,valid):
    total=store.sum(0)
    gm,gv=moments(total)
    assert (gm>0).all() and (gv>0).all()
    table=np.empty((len(store),4),dtype=np.float32)
    pool=store.reshape(len(groups),stride,5).sum(1)
    for c in sorted(set(groups)):
        members=[i for i,g in enumerate(groups) if g==c]
        # Average per reference, so small groups borrow more from the scale prior.
        group=pool[members].sum(0)/stride
        prior=shrink(group,(gm,gv),32)
        for i in members:
            sl=slice(i*stride,(i+1)*stride)
            mu,var=shrink(store[sl],prior,8)
            table[sl,:2]=mu
            table[sl,2:]=np.sqrt(var+.16*gv)
    counts=store[valid.reshape(-1),0]
    meta=dict(cells=len(counts),observed=int((counts>0).sum()),count_median=float(np.median(counts)),
              count_max=int(counts.max()),mean=gm.tolist(),sd=np.sqrt(gv).tolist())
    return dict(table=torch.from_numpy(table).half(),mean=torch.tensor(gm,dtype=torch.float32),
                sd=torch.tensor(np.sqrt(gv),dtype=torch.float32)),meta


def calibrate(raw,cell,stats,modes=MODES):
    """B is an anchored ratio; C is a rectified z-score restored to distance units."""
    out={}
    if "A" in modes:
        out["A"]=raw
    if set(modes)=={"A"}:
        return out
    ref=stats["table"][cell].float().T
    mu,scale=ref[:2],ref[2:].clamp_min(1e-6)
    mean,sd=stats["mean"][:,None],stats["sd"][:,None]
    if "B" in modes:
        alpha=.5*mean
        out["B"]=(raw*(mean+alpha)/(mu+alpha)).clamp(0,1)
    if "C" in modes or "D" in modes:
        z=((raw-mu).relu()*sd/scale).clamp(0,1)
        if "C" in modes:
            out["C"]=z
        if "D" in modes:
            out["D"]=(raw+z)*.5
    return out


def grids(model):
    obj=model.detector.matcher
    return ((obj.projection,obj.references),(obj.fine_projection,obj.fine_references))


def fit(model,data,folder):
    from tile_bank import template_id,read,digest,write
    import local_match as lm
    ref=model.detector.matcher
    files=sorted(data.glob("*/train/good/*.png"))
    order=read(Path("references.json"))
    assert len(files)==2252 and len(order)==len(ref.templates)==664
    tables=grids(model)
    accum=[np.zeros((refs.shape[0]*refs.shape[1],5),np.float64) for _,refs in tables]
    valid=[(refs[:,:,-1]>-5).cpu().numpy() for _,refs in tables]
    group_ids=defaultdict(list)
    self_ids=defaultdict(set)
    for i,(name,t) in enumerate(zip(order,ref.templates,strict=True)):
        group_ids[model.groups[i]].append(i)
        self_ids[template_id(t)].add(i)
    assert len(group_ids)==30
    start=perf_counter()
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
                    observe(accum[j],cell.cpu().numpy(),raw.cpu().numpy())
                if (begin+idx+1)%100==0:
                    print("fit",begin+idx+1,"of",len(files),c,round(perf_counter()-start,1),flush=True)
    assert coverage==set(range(664)) and len(records)==30
    state,meta={},{}
    for j,key in enumerate(SCALES):
        state[key],meta[key]=finalize(accum[j],model.groups,tables[j][1].shape[1],valid[j])
    tmp=folder/"calibration.tmp"
    torch.save(state,tmp)
    dst=folder/"calibration.pt"
    tmp.replace(dst)
    info=dict(records=records,scales=meta,seconds=perf_counter()-start,sha=digest(dst),bytes=dst.stat().st_size,
              source=digest(folder/"calibration.py"),order=digest(Path("references.json")))
    write(folder/"fit.json",info)
    return info
