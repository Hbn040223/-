"""Screen local refinements on the first 60 rows, then check on remaining development images."""
from match8_metrics import (TARGET, DATA, np, cv2, read, write, digest, ev, pixel_metrics,
                            diagnostics, PROJECT, time, PRODUCTS, single_ap)
from match8_local import variants


def evaluate(rows,ids,product):
    maps = {}
    masks = []
    for row,i in zip(rows,ids,strict=True):
        with np.load(TARGET/f"{i:03d}.npz",allow_pickle=False) as data:
            assert int(data["index"])==i
            base,robust = data["baseline"],data["robust"]
        rgb = cv2.cvtColor(cv2.imread(str(DATA/row["image"]),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION),
                           cv2.COLOR_BGR2RGB)
        maps.setdefault("baseline",[]).append(base)
        maps.setdefault("robust",[]).append(robust)
        for key,field in variants(product,base,robust,rgb):
            assert field.shape==base.shape and np.isfinite(field).all() and 0<=field.min() and field.max()<=1
            # Restore the native map for the same scoring interface as a single query.
            values = ev._resize_amap(cv2.resize(field,rgb.shape[1::-1]),*field.shape).astype("f")
            maps.setdefault(key,[]).append(values)
        mask = np.zeros_like(base,dtype=bool)
        if row["label"]:
            mask = ev._resize_mask(ev.load_gt_mask(str(DATA/row["mask"])),*base.shape).astype(bool)
        masks.append(mask)
    pools = {"pilot":[j for j,i in enumerate(ids) if i<60],
             "extra":[j for j,i in enumerate(ids) if i>=60],
             "full":list(range(len(ids)))}
    results = {}
    for subset,indices in pools.items():
        labels = [masks[i] for i in indices]
        measures = {}
        for key,values in maps.items():
            fields = [values[i] for i in indices]
            measures[key] = dict(**pixel_metrics(fields,labels,ev),point=diagnostics(fields,labels))
        print(product,subset,[(k,round(100*v["pixel_ap"],3),v["point"]["fp"]) for k,v in measures.items()],flush=True)
        results[subset] = dict(count=len(indices),metrics=measures)
    results["records"] = [dict(index=i,ap={k:single_ap(v[j],masks[j]) for k,v in maps.items()})
                          for j,i in enumerate(ids)]
    return results


if __name__=="__main__":
    cv2.setNumThreads(1)
    manifest = read(TARGET/"manifest.json")
    split = PROJECT/"项目记录/第二阶段/验证划分.json"
    assert digest(split)==manifest["config"]["split"]
    dev = {r["image"]:r for r in read(split)["development"]}
    paths = manifest["paths"]
    assert len(paths)==len(set(paths))==376 and set(paths)<=set(dev)
    result = {}
    for name in ("iron_lattice","wafer2","chip1"):
        ids = [i for i,p in enumerate(paths) if dev[p]["category"]==name]
        print("start",name,len(ids),flush=True)
        result[name] = evaluate([dev[paths[i]] for i in ids],ids,name)
        write(TARGET/("plus_"+name+".json"),result[name])
    write(TARGET/"match8plus.json",dict(products=result,config=manifest["config"],
          code={name:digest(TARGET/name) for name in ("match8_metrics.py","match8_local.py","match8_extra.py")}))
    print("COMPLETE",flush=True)
