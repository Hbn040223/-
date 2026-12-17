"""Paired replay of the integrated baseline and both fixed Round 16 candidates."""
from collections import defaultdict,deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic

import cv2
import numpy as np
import torch
from cache_refine14 import prepare,DEV

HISTORY = "740271a21ab05c61de519ffa581aa46351f66efb352a2bade987335aa20c39c7"
DEVELOPMENT = "27f310153720c02fe62e7b89fd0ae185e185e25fc525fa368b76c8a16b9b08e9"
MODEL = "582ce1971f69efc890efe944c9ec4b25ee5f7654b0bc2c4a4fa41753fc4f8ec3"
METHODS = ("base","joint","gentle")


@torch.inference_mode()
def evaluate_sample(row,image,raw,check,route,bank):
    from stability_study import truth
    from agreement16 import grid,appearance_vote,evidence,combine_extra
    low = grid(raw)
    rgb = cv2.resize(np.asarray(image),low.shape[::-1],interpolation=cv2.INTER_AREA)
    vote = appearance_vote(low,rgb)
    signals = evidence(rgb,bank[route]) if route in bank else np.zeros((*low.shape,3),"f")
    fields = {"base":low}
    for name in METHODS[1:]:
        updated = combine_extra(raw,signals,low,vote,name)
        assert updated.shape==image.size[::-1] and 0<=updated.min()<=updated.max()<=1
        if check is not None:
            assert np.array_equal(check[name],updated),name
        fields[name] = grid(updated)
    mask = truth(row,image.size)
    assert mask.shape==low.shape
    near = None
    if mask.any():
        d = cv2.distanceTransform((~mask).astype("u1"),cv2.DIST_L2,5)
        near = (d>0)&(d<=5)
    return mask,near,fields


def measure(path,cfg,rows,ref,results,scores,routes):
    from stability_study import ev,pixel_metrics,image_metrics
    from run_refine14 import error_counts
    masks,near,fields = zip(*results,strict=True)
    whole = image_metrics(rows,scores)
    metrics,counts = {},{}
    for name in METHODS:
        outputs = [d[name] for d in fields]
        metrics[name] = dict(**pixel_metrics(outputs,masks,ev),**whole)
        counts[name] = {str(q):error_counts(outputs,masks,near,q/100) for q in (10,70)}
    original = ref["metrics"]["integrated"]
    assert max(abs(metrics["base"][k]-v) for k,v in original.items())<1e-8
    for k in ("fp","normal","missed"):
        assert counts["base"]["70"][k]==ref["points"]["integrated"]["normal_fp" if k=="normal" else k]
    from tile_bank import write
    write(path,dict(config=cfg,n=len(rows),paths=[r["image"] for r in rows],scores=scores,
                    routes=routes,entry_checked=True,metrics=metrics,counts=counts))
    print("scored",path.stem,len(rows),[round(metrics[m]["pixel_ap"]*100,4) for m in METHODS],flush=True)


@torch.inference_mode()
def main():
    target,recipe,dev,previous = prepare()
    from tile_bank import read,write,digest,setup,PROJECT,DATA
    history = target.parent/"wht_integrated12_holdout_v1"/"summary.json"
    trial = target.parent/"wht_density16_v1"/"combined.json"
    model_path = trial.with_name("density.pt")
    assert digest(history)==HISTORY and digest(trial)==DEVELOPMENT
    reference = read(history)
    baseline = previous["config"]
    assert all(reference["config"][k]==v for k,v in baseline.items())
    trial_config = read(trial)["config"]
    assert trial_config["dev"]==reference["config"]["development"]==DEV
    assert digest(model_path)==trial_config["model"]==MODEL
    for name,h in trial_config["code"].items():
        assert digest(target/name)==h,name
    cfg = dict(history=HISTORY,development=DEVELOPMENT,split=baseline["split"],methods=list(METHODS),
               code=trial_config["code"],model=MODEL,runner=digest(Path(__file__)))
    groups = defaultdict(list)
    split = read(PROJECT/"项目记录/第二阶段/验证划分.json")
    paths = {r["image"] for r in split["holdout"]}
    assert len(paths)==len(split["holdout"])==448
    assert paths.isdisjoint(r["image"] for rows in dev.values() for r in rows)
    for r in split["holdout"]:
        groups[r["category"]].append(r)
    assert len(groups)==29 and groups.keys()==reference["per_class"].keys()
    for c,rows in groups.items():
        assert [r["image"] for r in rows]==reference["per_class"][c]["paths"]
    print("Checked",len(paths),"paths",len(groups),"categories",METHODS,flush=True)
    setup()
    torch.cuda.set_per_process_memory_fraction(.15,0)
    from tiled_match import TiledMatcher
    from focus_maps import normal_prints
    from stability_study import load_one,average
    import integrated12,agreement16
    torch.backends.cuda.matmul.allow_tf32 = False
    bank = torch.load(model_path,map_location="cuda",weights_only=True)
    assert bank.keys()==dev.keys()
    model = TiledMatcher()
    templates = normal_prints(DATA)
    dest = target/"metrics"
    dest.mkdir(exist_ok=True)
    total = 0
    pending = None
    start = monotonic()
    with ThreadPoolExecutor(3) as dec, ThreadPoolExecutor(2) as cpu, ThreadPoolExecutor(1) as scorer:
        for c in sorted(groups,key=lambda k:(-len(groups[k]),k)):
            rows = groups[c]
            ref = reference["per_class"][c]
            path = dest/(c+".json")
            if not path.exists():
                print("start",c,len(rows),total,round(monotonic()-start,1),flush=True)
                inputs = deque(dec.submit(load_one,r) for r in rows[:5])
                jobs = deque()
                results,scores,routes = [],[],[]
                for j,row in enumerate(rows):
                    image = inputs.popleft().result()
                    if j+5<len(rows):
                        inputs.append(dec.submit(load_one,rows[j+5]))
                    score,route,_,raw = integrated12.predict(model,image,recipe,templates,compare=True)
                    assert route==ref["routes"][j] and abs(score-ref["scores"][j])<1e-6
                    checks = None
                    if j==0:
                        checks = {}
                        for name in METHODS[1:]:
                            s,checks[name] = agreement16.predict(model,image,recipe,templates,bank,name)
                            assert s==score
                    scores.append(score)
                    routes.append(route)
                    jobs.append(cpu.submit(evaluate_sample,row,image,raw,checks,route,bank))
                    if len(jobs)>=4:
                        results.append(jobs.popleft().result())
                results.extend(job.result() for job in jobs)
                if pending is not None:
                    pending.result()
                pending = scorer.submit(measure,path,cfg,rows,ref,results,scores,routes)
            total += len(rows)
        if pending is not None:
            pending.result()
    records = {c:read(dest/(c+".json")) for c in groups}
    for c,r in records.items():
        assert r["config"]==cfg and r["paths"]==reference["per_class"][c]["paths"]
    result = dict(config=cfg,per_class=records,macro=average(records,METHODS),
                  peak_mib=torch.cuda.max_memory_allocated()/2**20)
    write(target/"summary.json",result)
    print("COMPLETE",total,round(monotonic()-start,1),digest(target/"summary.json"),flush=True)


if __name__=="__main__":
    main()
