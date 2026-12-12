"""Select a single method on development results, not an oracle per category."""
from statistics import mean,median

BASE="previous"
CANDIDATES=("guided","context","reference","scales","combined")


def select(records):
    assert len(records)==30 and "webbing" in records
    audit={}
    for method in CANDIDATES:
        def gains(key):
            return {c:r["metrics"][method][key]-r["metrics"][BASE][key] for c,r in records.items()}
        changes=gains("pixel_ap")
        ap=mean(changes.values())
        without=mean(v for c,v in changes.items() if c!="webbing")
        med=median(changes.values())
        robust=mean(sorted(changes.values())[3:-3])
        wins=sum(v>1e-6 for v in changes.values())
        f1=mean(gains("pixel_f1").values())
        pro=mean(gains("pixel_aupro").values())
        eligible=ap>=.001 and without>=.0005 and wins>=16 and med>0 and f1>=-.002 and pro>=-.003
        value=.40*ap+.25*robust+.15*med+.15*f1+.05*pro
        audit[method]=dict(ap_gain=ap,without_webbing=without,median=med,trimmed=robust,wins=wins,
                           f1_gain=f1,pro_gain=pro,eligible=eligible,value=value)
    best=[m for m in CANDIDATES if audit[m]["eligible"]]
    # If no method qualifies, evaluate the best global candidate as an explicit diagnostic.
    challenger=max(best or CANDIDATES,key=lambda m:audit[m]["value"])
    selected=challenger if best else BASE
    return dict(challenger=challenger,selected=selected,audit=audit)
