"""Pre-registered branch-wise eligibility. No per-product selection or holdout tuning."""
from statistics import mean

BRANCHES=("clean","full")


def weighted(m):
    return (13*(m["pixel_ap"]+m["pixel_f1"])+9*(m["image_ap"]+m["image_f1"])+6*m["pixel_aupro"])/50


def decide(per_class,branches):
    result={}
    for branch in branches:
        names=list(next(iter(per_class.values())))
        a=branch+"_A"
        audit={}
        for name in names:
            if not name.startswith(branch+"_") or name==a:
                continue
            def gain(k):
                return mean(v[name][k]-v[a][k] for v in per_class.values())
            deltas=[weighted(v[name])-weighted(v[a]) for v in per_class.values()]
            wins=sum(d>1e-7 for d in deltas)
            ap,im=gain("pixel_ap"),gain("image_ap")
            avg=mean(deltas)
            ok=avg>0 and wins>len(deltas)/2 and ap>=-.002 and im>=-.002 and max(ap,im)>=.001
            audit[name]=dict(wins=wins,weighted_gain=avg,pixel_gain=ap,image_gain=im,eligible=ok)
        eligible=[n for n,q in audit.items() if q["eligible"]]
        result[branch]=dict(selected=max(eligible,key=lambda n:audit[n]["weighted_gain"]) if eligible else a,
                            audit=audit)
    return result
