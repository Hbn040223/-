"""Control wafer2 resize and separate three-reference matching from axial correction."""
from match8_metrics import (TARGET, PROJECT, DATA, np, cv2, read, write, digest, ev,
                            pixel_metrics, diagnostics)
from match8_local import axial_response, localize


def run():
    cv2.setNumThreads(1)
    manifest = read(TARGET/"manifest.json")
    source = TARGET/"match8plus.json"
    previous = read(source)
    assert manifest["config"] == previous["config"]
    split = PROJECT/"项目记录/第二阶段/验证划分.json"
    assert digest(split)==manifest["config"]["split"]
    dev = {r["image"]:r for r in read(split)["development"]}
    maps = {name:[] for name in ("base_resize","robust_resize","base_axial","base_joint")}
    masks = []
    for i,path in enumerate(manifest["paths"]):
        row = dev[path]
        if row["category"]!="wafer2":
            continue
        with np.load(TARGET/f"{i:03d}.npz",allow_pickle=False) as data:
            assert int(data["index"])==i
            base,robust = data["baseline"],data["robust"]
        rgb = cv2.cvtColor(cv2.imread(str(DATA/path),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION),
                           cv2.COLOR_BGR2RGB)
        axial = axial_response(base)
        joint = localize("wafer2",axial,rgb)
        for outputs,field in zip(maps.values(),(base,robust,axial,joint),strict=True):
            values = ev._resize_amap(cv2.resize(field,rgb.shape[1::-1]),*field.shape).astype("f")
            outputs.append(values)
        mask = np.zeros_like(base,dtype=bool)
        if row["label"]:
            mask = ev._resize_mask(ev.load_gt_mask(str(DATA/row["mask"])),*base.shape).astype(bool)
        masks.append(mask)
    assert len(masks)==199
    measures = {}
    for key,fields in maps.items():
        values = dict(**pixel_metrics(fields,masks,ev),point=diagnostics(fields,masks))
        print(key,values["pixel_ap"],values["point"]["normal_fp"],flush=True)
        measures[key] = values
    write(TARGET/"control.json",dict(metrics=measures,source=digest(source),
          code=digest(TARGET/"match8_control.py"),count=len(masks)))


if __name__=="__main__":
    run()
