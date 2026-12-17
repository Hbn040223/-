"""Select the primary and a comparison using development measures only."""
from pathlib import Path
from hashlib import sha256
import json
from statistics import mean

FOCUS = ("remote_control","infusion_bottle_bottom5","iron_lattice")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def freeze(data,source_hash):
    cfg = data["config"]
    records = data["per_class"]
    assert len(records)==30 and sum(r["n"] for r in records.values())==1760
    assert set(FOCUS)<=set(cfg["protected"])
    assert all(r["config"]==cfg for r in records.values())
    # guard protects every flagged route. Additional methods can revise only unflagged ones.
    comparison = {}
    for m in ("guard","adaptive","background","coherent"):
        for c in cfg["protected"]:
            assert records[c]["metrics"][m]==records[c]["metrics"]["guard"]
        def gain(c,k="pixel_ap"):
            row = records[c]["metrics"]
            return 100*(row[m][k]-row["joint"][k])
        ap = sorted(gain(c) for c in records)
        f1,pro = (mean(gain(c,k) for c in records) for k in ("pixel_f1","pixel_aupro"))
        # Compare non-protected routes to guard independently. Penalize single-class gains.
        unguarded = [gain(c) for c in records if c not in cfg["protected"]]
        score = mean(ap)+.5*f1+.25*pro
        qualified = (m=="guard" or (min(unguarded)>=-2 and f1>=-.1 and pro>=-.2 and mean(ap[:-2])>=0))
        comparison[m] = dict(ap_pp=mean(ap),f1_pp=f1,pro_pp=pro,trimmed_pp=mean(ap[:-2]),
                             worst_outside=min(unguarded),eligible=qualified,selection_score=score)
    primary = max((m for m,r in comparison.items() if r["eligible"]),key=lambda m:comparison[m]["selection_score"])
    secondary = "guard" if primary!="guard" else "adaptive"
    return dict(primary=primary,comparison=secondary,development=source_hash,protected=cfg["protected"],
                model=cfg["model"],code=cfg["code"],selection=comparison)


if __name__=="__main__":
    source = Path("summary.json")
    plan = freeze(json.loads(source.read_bytes()),digest(source))
    plan["selector"] = digest(Path(__file__))
    out = Path("frozen.json")
    out.write_text(json.dumps(plan,indent=2,allow_nan=False)+"\n")
    print("FROZEN",plan["primary"],plan["comparison"],digest(out))
    print(plan["selection"])
