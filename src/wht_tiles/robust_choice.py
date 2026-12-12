"""Robust selection on development data only. No model fitting or test-time adaptation."""
from collections import defaultdict
from hashlib import sha256
import numpy as np

BINS=16384
CORE=("baseline","gentle","fusion","dark","detail")


def rank(path):
    return sha256(("stable60-v1/"+path).encode()).hexdigest()


def expand(rows,first,cap=44):
    paths=[r["image"] for r in rows]
    initial=[p for p in paths if p in first]
    assert len(set(paths))==len(paths) and len(initial)<=cap
    remainder=sorted(set(paths)-set(initial),key=rank)
    keep=set(initial+remainder[:cap-len(initial)])
    return [r for r in rows if r["image"] in keep]


def subsets(rows,first):
    """Pre-fixed, label-stratified folds and leave-one-defect-out stress checks."""
    yes=[i for i,r in enumerate(rows) if r["label"]]
    no=[i for i,r in enumerate(rows) if not r["label"]]
    ans={"all":list(range(len(rows)))}
    groups=defaultdict(list)
    for i in yes:
        groups[rows[i]["defect"]].append(i)
    key=lambda i:rank(rows[i]["image"])
    count=min(5,len(yes))
    for idx in range(count):
        drop=set(sorted(yes,key=key)[idx::count]+sorted(no,key=key)[idx::count])
        if any(i not in drop for i in yes):
            ans["omit"+str(idx)]=[i for i in ans["all"] if i not in drop]
    for tag,in_first in [("previous",True),("extra",False)]:
        selected=[i for i in ans["all"] if (rows[i]["image"] in first)==in_first]
        if len(selected)<len(rows) and len(set(yes).intersection(selected))>=3:
            ans[tag]=selected
    for tag,indices in sorted(groups.items()):
        if len(indices)>=3 and len(yes)-len(indices)>=3:
            ans["without_"+tag]=[i for i in ans["all"] if i not in indices]
    return ans


def histogram(heat,mask):
    """Compact, per-image score histograms for development resampling only."""
    assert heat.shape==mask.shape and np.isfinite(heat).all() and heat.min()>=0 and heat.max()<=1
    # More resolution at small values, where most anomaly scores lie.
    code=np.minimum(np.sqrt(heat)*BINS,BINS-1).astype(np.int32)
    return np.stack((np.bincount(code.ravel(),minlength=BINS),
                     np.bincount(code[mask],minlength=BINS))).astype(np.int32)


def metrics(histograms,folds):
    counts=np.stack(histograms).astype(np.float64)
    w=np.zeros((len(folds),len(counts)))
    for i,j in enumerate(folds.values()):
        w[i,j]=1.
    blocks=(w@counts.reshape(len(counts),-1)).reshape(len(w),2,BINS)[:,:,::-1]
    n,tp=blocks.cumsum(axis=-1).transpose(1,0,2)
    assert (tp[:,-1]>0).all()
    ap=((tp/np.maximum(1,n))*blocks[:,1]).sum(-1)/tp[:,-1]
    f1=(2*tp/(n+tp[:,-1:])).max(-1)
    return {k:dict(ap=float(a),f1=float(b)) for k,a,b in zip(folds,ap,f1)}


def select(scores,npos,options):
    """Reject brittle gains. A category never switches to an unanchored tile-only map."""
    base=scores["baseline"]
    threshold=.01 if npos>=15 else (.015 if npos>=6 else .025)
    candidates={}
    for name,s in scores.items():
        if name=="baseline":
            continue
        gain={k:v["ap"]-base[k]["ap"] for k,v in s.items()}
        reps=[a for k,a in gain.items() if k.startswith("omit")]
        stress=[a for k,a in gain.items() if k!="all"]
        if not stress:
            stress=[gain["all"]]
        win=sum(a>0 for a in reps)/max(1,len(reps))
        f1=s["all"]["f1"]-base["all"]["f1"]
        safe=(name!="tiles" and npos>=3 and gain["all"]>=threshold and f1>=-.015
              and win>=.8 and min(stress)>=-.025)
        value=.45*gain["all"]+.35*float(np.median(stress))+.15*min(stress)+.05*f1
        candidates[name]=dict(ap_gain=gain["all"],min_gain=min(stress),wins=win,
                              f1_gain=f1,robust_value=value,admissible=safe)
    def choose(pool):
        keys=[k for k in pool if k!="baseline" and candidates[k]["admissible"]]
        return max(keys,key=lambda k:candidates[k]["robust_value"]) if keys else "baseline"
    return dict(core=choose(CORE),stable=choose(options),audit=candidates,threshold=threshold)


def repeat_selection(rows,first,bins,perf,options):
    """Rerun the full rule after omitting one image (<20) or one stratified fold.

    Compare to choosing the largest full-sample AP on the SAME candidates.
    These diagnostics do not decide the holdout recipe.
    """
    def choose_now(scores,subset):
        d=select(scores,sum(r["label"] for r in subset),options)
        return dict(stable=d["stable"],core=d["core"],
                    best_ap=max(options,key=lambda k:scores[k]["all"]["ap"]))
    full=choose_now(perf,rows)
    modes=[]
    if len(rows)<20:
        kind="leave_one"
        outer=[[i for i in range(len(rows)) if i!=j] for j in range(len(rows))]
    else:
        kind="leave_fold"
        outer=[v for k,v in subsets(rows,first).items() if k.startswith("omit")]
    for indices in outer:
        sub=[rows[i] for i in indices]
        if sum(r["label"] for r in sub)<1:
            continue
        folds=subsets(sub,first)
        scores={k:metrics([bins[k][i] for i in indices],folds) for k in options}
        modes.append(choose_now(scores,sub))
    match={k:sum(m[k]==v for m in modes) for k,v in full.items()}
    return dict(kind=kind,full=full,replicates=modes,matches=match)
