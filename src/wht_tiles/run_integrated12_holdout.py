"""Replay the locked integrated detector and the 60.753% detector on the original 448."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic
import torch
from run_multi10 import setup_paths

DEVELOPMENT = "019d4d90856e418f96adbd070684ee823cdcc8737d1224b5ccf87b9d9c74abc3"
ARCHIVE = "ddeb904cd2746e5527ba4d8c07e175bf6a4f9a434bce0df9486840151278baa6"
BASE = "deed27e5e2941ecd7486d6e75fa6753c5918950dcb35df4e316b91331a225fa3"


@torch.inference_mode()
def main():
    target,surface,folders = setup_paths()
    from tile_bank import setup,read,digest,write,PROJECT,DATA,SPLIT_HASH
    setup()
    torch.cuda.set_per_process_memory_fraction(.15,0)
    prior = target.parent/"wht_integrated12_v1"/"summary.json"
    hist = target.parent/"wht_global30_v4"
    assert digest(prior)==DEVELOPMENT and digest(hist/"summary.json")==ARCHIVE
    assert digest(surface/"summary.json")==BASE
    cfg = read(prior)["config"]
    assert cfg["recipe"]==digest(surface/"frozen.json")
    for name,h in cfg["code"].items():
        assert digest(target/name)==h,name
    for folder in folders[1:]:
        record = read(folder/("trial/selection.json" if folder==folders[-1] else "frozen.json"))
        for name,h in record["config"]["code"].items():
            assert digest(folder/name)==h,name

    from integrated12_study import NAMES,TARGETS,replay,score_and_save,average
    from tiled_match import TiledMatcher
    from focus_maps import normal_prints
    split = PROJECT/"项目记录/第二阶段/验证划分.json"
    assert digest(split)==SPLIT_HASH==cfg["split"]
    data = read(split)
    paths = {r["image"] for r in data["holdout"]}
    assert len(data["holdout"])==len(paths)==448
    assert paths.isdisjoint(r["image"] for r in data["development"])
    groups = defaultdict(list)
    for row in data["holdout"]:
        groups[row["category"]].append(row)
    recipe = read(surface/"frozen.json")["recipe"]
    assert set(groups)==set(recipe) and len(groups)==29
    assert list(TARGETS)==cfg["targets"]
    originals = read(surface/"summary.json")["per_class"]
    controls = {}
    for c,rows in groups.items():
        old = read(hist/"holdout"/(c+".json"))
        assert old["paths"]==[r["image"] for r in rows]
        assert old["config"]["base"]==cfg["recipe"] and old["config"]["split"]==SPLIT_HASH
        assert max(abs(old["metrics"]["previous"][k]-v)
                   for k,v in originals[c]["surface"].items())<1e-6
        controls[c] = old
    config = dict(**cfg,development=DEVELOPMENT,archive=ARCHIVE,baseline=BASE,
                  runner=digest(Path(__file__)),partition="holdout")
    print("Checked paths",len(paths),"categories",len(groups),"loading detector",flush=True)
    model = TiledMatcher()
    templates = normal_prints(DATA)
    order = list(TARGETS)+sorted(set(groups)-set(TARGETS),key=lambda k:(-len(groups[k]),k))
    dest = target/"metrics"
    dest.mkdir(exist_ok=True)
    start = monotonic()
    pending = None
    total = 0
    with ThreadPoolExecutor(3) as dec, ThreadPoolExecutor(2) as cpu, ThreadPoolExecutor(1) as scorer:
        for c in order:
            rows,old = groups[c],controls[c]
            path = dest/(c+".json")
            if not path.exists():
                print("start",c,len(rows),total,round(monotonic()-start,1),flush=True)
                result = replay(model,recipe,templates,rows,old,dec,cpu)
                if pending is not None:
                    pending.result()
                pending = scorer.submit(score_and_save,path,config,rows,old,*result)
                del result
            total += len(rows)
        if pending is not None:
            pending.result()
    records = {c:read(dest/(c+".json")) for c in order}
    for c,r in records.items():
        assert r["config"]==config and r["paths"]==controls[c]["paths"]
    result = dict(config=config,per_class=records,macro=average(records,NAMES),
                  peak_mib=torch.cuda.max_memory_allocated()/2**20)
    write(target/"summary.json",result)
    print("COMPLETE",total,round(monotonic()-start,1),digest(target/"summary.json"),flush=True)


if __name__=="__main__":
    main()
