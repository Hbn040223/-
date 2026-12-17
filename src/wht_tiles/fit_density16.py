"""Train the normal-only bank in a separate process before accessing development data."""
from pathlib import Path
from hashlib import sha256
import json
from time import monotonic
import numpy as np
import torch
from density16_features import SEED,BUDGET
from density16 import COMPONENTS,STEPS,fit,calibrate


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


@torch.inference_mode()
def main():
    start = monotonic()
    torch.cuda.set_per_process_memory_fraction(.10,0)
    torch.backends.cuda.matmul.allow_tf32 = False
    print(torch.cuda.get_device_name(),flush=True)
    source = Path("training/manifest.json")
    m = json.loads(source.read_bytes())
    assert m["seed"]==SEED and m["budget"]==BUDGET
    assert m["code"]==digest("density16_features.py")
    assert len(m["groups"])==30
    outputs,stats = {},{}
    for i,(c,entry) in enumerate(sorted(m["groups"].items())):
        assert all(Path(p).parts[:3]==(c,"train","good") for p in entry["files"])
        file = Path("training")/(c+".npy")
        assert digest(file)==entry["sha"]
        x = torch.from_numpy(np.load(file)).cuda()
        assert x.shape==(BUDGET,12)
        model = fit(x,SEED+i)
        q = calibrate(x,model)
        assert torch.isfinite(q).all() and (q[1:]>=q[:-1]).all()
        outputs[c] = tuple(t.cpu() for t in (*model,q))
        stats[c] = dict(n=len(entry["files"]),q=q.cpu().tolist(),active=int((model[2]>.001).sum()))
        print("fitted",c,stats[c]["active"],round(monotonic()-start,1),flush=True)
    assert sum(v["n"] for v in stats.values())==2252
    path = Path("density.pt")
    torch.save(outputs,path)
    summary = dict(code={n:digest(n) for n in ("density16_features.py","density16.py","fit_density16.py")},
                   manifest=digest(source),seed=SEED,budget=BUDGET,components=COMPONENTS,steps=STEPS,
                   model=digest(path),size=path.stat().st_size,groups=stats,seconds=monotonic()-start,
                   peak_mib=torch.cuda.max_memory_allocated()/2**20)
    Path("fit.tmp").write_text(json.dumps(summary,allow_nan=False,indent=2))
    Path("fit.tmp").replace("fit.json")
    print("COMPLETE",len(outputs),summary["size"],summary["model"],flush=True)


if __name__=="__main__":
    main()
