"""Build the sidecar for the unmodified wht_vit e4f4cea model from train/good only."""
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
import cv2
import numpy as np
import torch
from torch.nn import functional as F

BASE = Path("../wht_vit_e4f4cea_448_v1")
PROJECT = Path("../../..")
DATA = PROJECT / "runs/stage4/full30_v1/Omni-AD-30-release"
EXP = BASE / "experiments/vit_ad"
sys.path.insert(0, str(EXP.resolve()))
sys.path.insert(0, str((PROJECT / "赛事资料/官方离线评测脚本").resolve()))
SIDE, DIM = 42, 256
TAPS = (6, 12)
MODEL_HASH = "b956f695029a43181837480602f24fd2c94b24ca022270a1f4becfc4ff2dfed2"
SPLIT_HASH = "fce505814aee304f1b69eb306b9a08019a85cfa151a5ac5d45e772de720f9c54"


def setup():
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(.2, 0)
    print(torch.__version__, cv2.__version__, torch.cuda.get_device_name(), flush=True)
    for name, expected in {
        "local_match.py":"bfd7226123679ddeada537d5de579641fc5f1a09f203d5bc7358bcba88c31f6e",
        "vit_ad.py":"723f2a0efa6bc3aa4448e8167afd8c9e9b349c82a5225e9041f64bfb4d759106",
        "evaluate_full.py":"0fad74adc267f56f135ab625f6b33e25e379aabb619c1d8266e77593322616a9"
    }.items():
        assert digest(EXP / name) == expected
    assert read(BASE/"holdout/summary.json")["model_sha256"] == MODEL_HASH


def read(p):
    return json.loads(p.read_bytes())


def digest(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda:f.read(4<<20),b""):
            h.update(block)
    return h.hexdigest()


def write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2),encoding="utf-8")
    tmp.replace(path)


def tile_boxes(h, w):
    th, tw = [min(v,max((v+2)//2,round(v*.6))) for v in (h,w)]
    return [(y,x,y+th,x+tw) for y in (0,h-th) for x in (0,w-tw)]


def tile_inputs(rgb):
    from local_match import prepare_rgb
    return np.stack([prepare_rgb(rgb[y:Y,x:X],SIDE) for y,x,Y,X in tile_boxes(*rgb.shape[:2])])


def encode_tiles(encoder, crops):
    x = torch.from_numpy(crops).to(encoder.cls_token.device,torch.float32).permute(0,3,1,2)/255
    with torch.autocast(x.device.type,dtype=torch.float16,enabled=x.is_cuda):
        layers = encoder.token_layers((x-encoder.rgb_mean)/encoder.rgb_std,TAPS)
    features = F.normalize(torch.cat([f[:,1:] for f in layers],-1).float(),dim=-1)
    return features.half(), (x.shape[-2]//14,x.shape[-1]//14)


def template_id(arr):
    return hashlib.sha256(np.ascontiguousarray(arr)).hexdigest()


def id_path(path):
    from local_match import detail_template,read_rgb
    return template_id(detail_template(read_rgb(path))),path


def resolve_refs(templates, data=DATA):
    ids = [template_id(t.numpy()) for t in templates]
    wanted = set(ids)
    paths = sorted(data.glob("*/train/good/*.png"))
    if len(ids) < 12 or len(paths) < len(ids):
        raise ValueError('Need at least twelve training references')
    found = {}
    with ThreadPoolExecutor(3) as pool:
        for n,(h,p) in enumerate(pool.map(id_path,paths),1):
            if h in wanted:
                found.setdefault(h,[]).append(p)
            if n%400==0:
                print("training search",n,"matched",len(found),flush=True)
    if wanted != found.keys():
        raise ValueError('Missing normal references')
    for h,options in found.items():
        if len(options)>1 and len({digest(p) for p in options})>1:
            raise ValueError("Ambiguous training reference "+h)
    return [found[h][0] for h in ids]


def train_crops(path):
    from local_match import read_rgb
    return tile_inputs(read_rgb(path))


@torch.inference_mode()
def main(*, rebuilt=None, data=None):
    start=time.perf_counter()
    if rebuilt is None:
        setup()
    else:
        cv2.setNumThreads(1)
        torch.set_num_threads(2)
    from vit_ad import PatchEncoder
    if Path("tiles.pt").exists():
        raise FileExistsError("Use a separate experiment folder")
    model=BASE/"model.pt" if rebuilt is None else rebuilt
    parent=digest(model)
    if rebuilt is None and parent!=MODEL_HASH:
        raise ValueError("Archived model mismatch")
    ck=torch.load(model,weights_only=True,map_location="cpu",mmap=True)
    assert ck["version"]==5
    encoder=PatchEncoder("dinov2_small")
    encoder.load_state_dict(ck["encoder"])
    encoder.eval().requires_grad_(False).cuda()
    data = DATA if data is None else data
    if ck["version"] != 5 or ck["backbone"] != "dinov2_small" or sum(ck["normal_images"].values()) != len(list(data.glob("*/train/good/*.png"))):
        raise ValueError("Expected full multiscale model")
    paths=resolve_refs(ck["bank"]["templates"],data)
    write(Path("references.json"),[p.relative_to(data).as_posix() for p in paths])
    print("normal reference order matched",len(paths),flush=True)
    grids,bank=[],[]
    with ThreadPoolExecutor(2) as pool:
        for i in range(0,len(paths),12):
            for crops in pool.map(train_crops, paths[i:i+12]):
                tokens,grid=encode_tiles(encoder,crops)
                bank.append(tokens.cpu())
                grids.append(grid)
            print("tiles",len(bank),flush=True)
    # Uncentered PCA on a deterministic sample of normal patch tokens.
    sample=torch.cat([b.flatten(0,1)[::113] for b in bank]).double()
    _,v=torch.linalg.eigh(sample.T@sample/len(sample))
    projection=v[:,-DIM:].flip(1).float().contiguous()
    proj=projection.cuda()
    for i,b in enumerate(bank):
        bank[i]=F.normalize(b.cuda().float()@proj,dim=-1).half().cpu()
    assert all(torch.isfinite(b).all() for b in bank)
    metadata=dict(parent=parent,side=SIDE,taps=list(TAPS),dimension=DIM,
                  training_images=sum(ck["normal_images"].values()),references=len(bank),code=digest(Path(__file__)),
                  order=digest(Path("references.json")),patches=sum(b.numel()//DIM for b in bank))
    print("saving",metadata,flush=True)
    torch.save(dict(metadata=metadata,projection=projection,bank=bank,grids=grids),"tiles.partial")
    Path("tiles.partial").replace("tiles.pt")
    write(Path("build.json"),dict(**metadata,elapsed_s=time.perf_counter()-start,
        bytes=Path("tiles.pt").stat().st_size,peak_mib=torch.cuda.max_memory_allocated()/2**20))
    print("ready",flush=True)


if __name__=="__main__":
    main()
