"""Six paired full-image matchers. No product labels or masks are used."""
from hashlib import sha256
import math
import numpy as np
import torch

METHODS = ("A","B1","B2","C1","C2","C3")


def identities(templates):
    return [sha256(np.ascontiguousarray(t)).hexdigest() for t in templates]


def distinct(names):
    seen = set()
    keep = []
    for j,key in enumerate(names):
        if key not in seen:
            seen.add(key)
            keep.append(j)
    return keep


def distances(query,bias,bank):
    keys = bank.flatten(0,1).T
    dots = []
    for q in query.split(768):
        dots.append((q@keys).view(len(q),len(bank),-1).amax(-1))
    return 1 + bias - torch.cat(dots)


@torch.inference_mode()
def fit(ref,uid):
    """Use each distinct frozen normal template once as a query, excluding its own hash."""
    import local_match as lm
    unique = distinct(uid)
    desc = ref.descriptions[unique]
    ranked = (desc@desc.T).fill_diagonal_(-torch.inf).topk(lm.NEIGHBORS).indices.tolist()
    tau,samples = [],[]
    for bank in (ref.references,ref.fine_references):
        gaps = []
        for i,neighbors in zip(unique,ranked,strict=True):
            ids = [unique[k] for k in neighbors]
            assert uid[i] not in [uid[j] for j in ids]
            q = bank[i].float()
            q = q[q[:,-1]>-5]
            # The common query bias cancels when taking differences of ordered distances.
            q[:,-1] = 1.
            d = distances(q,0.,bank[ids].float())
            best = d.topk(2,dim=1,largest=False).values
            gaps.append(.5*(best[:,1]-best[:,0]))
        x = torch.cat(gaps).cpu().numpy()
        tau.append(float(np.median(x)))
        samples.append(len(x))
        assert tau[-1]>0 and np.isfinite(tau[-1])
        print("training patches",samples[-1],tau[-1],flush=True)
    return dict(tau=tau,patches=samples,templates=len(unique),excluded_identical=True)


def image_gate(sim):
    """Conservative attenuation if the best global match is more isolated than the second."""
    a,b,c = sim[:3]
    margin = max(0.,(a-b)-(b-c))
    return math.exp(-margin/max(1.-a,.05))


def variants(d,keep,sim,tau):
    """d is in the original (unhalved) matcher units. Preserve the image-score path."""
    assert len(keep)>0 and tau>0
    top = d.topk(min(3,d.shape[1]),dim=1,largest=False).values
    original = .5*top[:,0]
    robust = .5*top.mean(1)
    if len(keep)<3:
        return torch.stack([original]*6+[robust]).clamp_(0,1),[0.,0.,0.,0.,0.]
    best,rank = d[:,keep].topk(3,dim=1,largest=False)
    a,b,c = (.5*best).unbind(1)
    avg = .5*best.mean(1)
    delta = avg-a
    w = (b-a)/((b-a)+2*(c-b)+tau)
    gate = image_gate([sim[j] for j in keep[:3]])
    aligned = rank[:,0]==0
    gated = w*gate
    guarded = torch.where(aligned,gated,w)
    fields = torch.stack((original,avg,.5*(a+avg),a+w*delta,a+gated*delta,a+guarded*delta,robust))
    stats = [w.mean(),gated.mean(),guarded.mean(),aligned.float().mean(),w.new_tensor(gate)]
    return fields.clamp_(0,1),torch.stack(stats).tolist()


def match(tokens,grid,ids,projection,references,keep,sim,tau):
    import local_match as lm
    from torch.nn.functional import normalize
    xy = lm.coordinates(grid,tokens.device)
    features = normalize(tokens[0]@projection,dim=-1)
    query = torch.cat((features,xy*math.sqrt(2*lm.POSITION_COST),
                       torch.zeros_like(xy[:,:1]),torch.ones_like(xy[:,:1])),1)
    d = distances(query,lm.POSITION_COST*xy.square().sum(1,keepdim=True),
                  references.index_select(0,ids).float())
    maps,stats = variants(d,keep,sim,tau)
    return maps.reshape(-1,*grid).cpu().numpy(),stats
