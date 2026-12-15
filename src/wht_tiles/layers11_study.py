"""Run all 30 development classes, score in RAM, checkpoint results per class."""
from collections import deque,defaultdict
from concurrent.futures import ThreadPoolExecutor
from time import monotonic
import numpy as np
import torch

from tile_bank import SPLIT_HASH,PROJECT,DATA,read,write,digest
from stability_study import load_one,ev,truth,pixel_metrics,image_metrics,average
from focus_maps import normal_prints
from stable_maps import local_map
from tiled_match import vote
from multi10_score import diagnostics
from multi10_study import refine
from layers11_bank import CaptureSix
from layers11_fusion import METHODS,fuse_layers


def features(model,image,banks,scales,recipe):
    import local_match as lm
    rgb = np.asarray(image)
    ref = model.detector.matcher
    encoder = CaptureSix(model.detector.encoder)
    fields,stats,robust = [],[],[]
    for j,(side,proj,bank) in enumerate(((lm.GRID_SIDE,ref.projection,ref.references),
                                         (lm.FINE_SIDE,ref.fine_projection,ref.fine_references))):
        pixels = lm.prepare_rgb(rgb,side)
        desc,tokens = lm.embed(encoder,pixels[None])
        if j==0:
            sim,ids = (desc@ref.descriptions.T)[0].topk(lm.NEIGHBORS)
            indices = ids.tolist()
        grid = (pixels.shape[0]//14,pixels.shape[1]//14)
        deep,stable = lm.match_patches(tokens,grid,ids,proj,bank)
        identity = torch.eye(encoder.patch.shape[1],device=ids.device)
        detail,_ = lm.match_patches(encoder.patch[None],grid,ids,identity,banks[j])
        maps,info = fuse_layers(deep,detail,scales[j]["ratio"],j==1)
        fields.append(maps)
        stats.append(info)
        robust.append(stable)
    score = (.5*lm.image_score(robust[0])+.5*lm.image_score(robust[1])
             +.2*(1-float(sim[:3].mean())))/1.4
    route = vote([model.groups[i] for i in indices[:6]])
    plan = recipe.get(route,["baseline","keep","keep"])
    tile = local_map(model,rgb,indices) if plan[0] not in ("baseline","support") else None
    normals = [ref.templates[i] for i in indices[:6]]
    smooth = ref.contrasts is not None and np.mean([ref.contrasts[i] for i in indices[:6]])<8
    return float(np.clip(score,0,1)),route,stats,(rgb,plan,route,fields,tile,normals,smooth,indices)


def finish(row,parts,templates):
    rgb = parts[0]
    mask = truth(row,rgb.shape[1::-1])
    fields = []
    for heat in refine(parts,templates):
        assert heat.shape==rgb.shape[:2] and np.isfinite(heat).all() and 0<=heat.min() and heat.max()<=1
        fields.append(ev._resize_amap(heat,*mask.shape) if heat.shape!=mask.shape else heat.astype(np.float64))
    assert len(fields)==len(METHODS)
    return fields,mask


def evaluate(model,banks,scales,recipe,templates,rows,prior,dec,cpu):
    assert [r["image"] for r in rows]==prior["paths"]
    inputs,outputs = deque(),deque()
    batch,scores,stats = [],[],[]
    for i,row in enumerate(rows):
        if i==0:
            inputs.extend(dec.submit(load_one,r) for r in rows[:5])
        image = inputs.popleft().result()
        if i+5<len(rows):
            inputs.append(dec.submit(load_one,rows[i+5]))
        score,route,info,parts = features(model,image,banks,scales,recipe)
        assert route==prior["routes"][i] and abs(score-prior["scores"][i])<1e-6,(i,route,score)
        scores.append(score)
        stats.append(info)
        outputs.append(cpu.submit(finish,row,parts,templates))
        if len(outputs)>=6:
            batch.append(outputs.popleft().result())
    batch.extend(job.result() for job in outputs)
    return batch,scores,stats


def score_and_save(path,config,rows,prior,batch,scores,stats):
    import cv2
    whole = image_metrics(rows,scores)
    masks = [mask for _,mask in batch]
    components = []
    for mask in masks:
        if mask.any():
            _,idx,cc,_ = cv2.connectedComponentsWithStats(mask.astype("u1"),connectivity=8)
            components.append((idx,cc[1:,cv2.CC_STAT_AREA]))
        else:
            components.append(None)
    def score(j):
        fields = [x[j] for x,_ in batch]
        return dict(**pixel_metrics(fields,masks,ev),**whole),diagnostics(fields,masks,components)
    with ThreadPoolExecutor(3) as pool:
        results = list(pool.map(score,range(len(METHODS))))
    metrics,points = [dict(zip(METHODS,col,strict=True)) for col in zip(*results)]
    errors = {k:abs(metrics["A"][k]-v) for k,v in prior["metrics"]["previous"].items()}
    err = max(abs(a-b) for a,b in zip(prior["scores"],scores,strict=True))
    assert max(errors.values())<1e-5 and err<1e-6,(path,errors,err)
    record = dict(config=config,count=len(rows),metrics=metrics,points=points,errors=errors,
                  max_score_err=err,stats=np.mean(stats,axis=0).tolist())
    write(path,record)
    print("scored",path.stem,len(rows),[round(v["pixel_ap"]*100,3) for v in metrics.values()],
          "err",max(errors.values()),flush=True)


def run(target,surface,model,banks,fit):
    split = PROJECT/"项目记录/第二阶段/验证划分.json"
    assert digest(split)==SPLIT_HASH
    data = read(split)
    dev = defaultdict(list)
    for row in data["development"]:
        dev[row["category"]].append(row)
    assert len(dev)==30 and set(dev)==set(model.groups)
    recipe = read(surface/"frozen.json")["recipe"]
    templates = normal_prints(DATA)
    old = target.parent/"wht_multi10_v1"
    reference = read(old/"manifest.json")
    paths = reference["paths"]
    assert len(paths)==len(set(paths))==1760 and set(paths)=={r["image"] for r in data["development"]}
    assert set(paths).isdisjoint(r["image"] for r in data["holdout"])
    names = ("run_layers11.py","layers11_bank.py","layers11_fusion.py","layers11_study.py",
             "run_multi10.py","multi10_study.py","multi10_distance.py","multi10_score.py")
    manifest = dict(paths=paths,split=SPLIT_HASH,recipe=digest(surface/"frozen.json"),
                    methods=list(METHODS),fit=digest(target/"fit.json"),parent=digest(old/"summary.json"),
                    code={k:digest(target/k) for k in names})
    assert manifest["recipe"]==reference["recipe"]
    if (target/"manifest.json").exists():
        assert read(target/"manifest.json")==manifest
    else:
        write(target/"manifest.json",manifest)
    cfg = dict(manifest=digest(target/"manifest.json"),score=digest(target/"layers11_study.py"))
    dest = target/"metrics"
    dest.mkdir(exist_ok=True)
    order = list(dict.fromkeys(p.split("/")[0] for p in paths))
    assert len(order)==30
    start = monotonic()
    pending = None
    total = 0
    with ThreadPoolExecutor(3) as dec, ThreadPoolExecutor(4) as cpu, ThreadPoolExecutor(1) as scorer:
        for c in order:
            rows = dev[c]
            path = dest/(c+".json")
            old_class = read(target.parent/"wht_global30_v4"/"development"/(c+".json"))
            assert old_class["config"]["base"]==manifest["recipe"] and old_class["config"]["split"]==SPLIT_HASH
            if not path.exists():
                print("start",c,len(rows),total,round(monotonic()-start,1),flush=True)
                result = evaluate(model,banks,fit["scales"],recipe,templates,rows,old_class,dec,cpu)
                if pending is not None:
                    pending.result()
                pending = scorer.submit(score_and_save,path,cfg,rows,old_class,*result)
                del result
            total += len(rows)
        if pending is not None:
            pending.result()
    records = {c:read(dest/(c+".json")) for c in order}
    assert all(r["config"]==cfg and r["count"]==len(dev[c]) for c,r in records.items())
    summary = dict(config=cfg,macro=average(records,METHODS),per_class=records,fit=fit,
                   peak_mib=torch.cuda.max_memory_allocated()/2**20)
    write(target/"summary.json",summary)
    print("COMPLETE",total,round(monotonic()-start,1),digest(target/"summary.json"),flush=True)
