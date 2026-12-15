"""Training only: independent normalized DINOv2 block-6 keys on both frozen grids."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic
import math
import torch
from torch.nn import functional as F


class CaptureSix:
    """Let the original retrieval and layer 9+12 features pass through unmodified."""
    def __init__(self,encoder):
        self.encoder = encoder

    def __getattr__(self,name):
        return getattr(self.encoder,name)

    def token_layers(self,x,taps):
        assert tuple(taps)==(6,9,12)
        layers = self.encoder.token_layers(x,taps)
        self.patch = F.normalize(layers[0][0,1:].float(),dim=-1)
        return layers


def scale_pair(deep,detail,indices):
    """Median distance alignment from distinct normal templates, with self excluded."""
    from multi10_distance import distances
    chunks = []
    for bank in (deep,detail):
        values = []
        for i,neighbors in indices:
            q = bank[i].float()
            q = q[q[:,-1]>-5]
            bias = -q[:,-1:].clone()
            q[:,-1] = 1
            d = distances(q,bias,bank[neighbors].float()).amin(1)
            values.append((.5*d).clamp(0,1))
        x = torch.cat(values)
        chunks.append(x)
    stats = [torch.quantile(x,torch.tensor([.5,.9,.99],device=x.device)).tolist() for x in chunks]
    assert all(s[0]>0 for s in stats) and chunks[0].shape==chunks[1].shape
    return dict(ratio=stats[0][0]/stats[1][0],deep=stats[0],detail=stats[1],patches=len(x))


def fit(model,uid,target):
    from tile_bank import DATA,read,write,digest,template_id
    from multi10_distance import distinct
    import local_match as lm
    fit_path = target/"fit.json"
    ref = model.detector.matcher
    order = Path("references.json")
    config = dict(code=digest(target/"layers11_bank.py"),order=digest(order))
    files = read(order)
    assert len(files)==len(uid)==664 and len(set(uid))==652
    assert all(Path(p).parts[1:3]==("train","good") and len(Path(p).parts)==4 for p in files)
    desc = [ref.references,ref.fine_references]
    encoder = CaptureSix(model.detector.encoder)
    if fit_path.exists():
        meta = read(fit_path)
        assert meta["config"]==config and digest(target/"six.pt")==meta["sha"]
        return torch.load(target/"six.pt",map_location="cuda",weights_only=True),meta

    def decode(i):
        rgb = lm.read_rgb(DATA/files[i])
        assert template_id(lm.detail_template(rgb))==uid[i],files[i]
        return [lm.prepare_rgb(rgb,s) for s in (lm.GRID_SIDE,lm.FINE_SIDE)]

    started = monotonic()
    banks = []
    for deep in desc:
        buf = deep.new_zeros((*deep.shape[:2],388))
        buf[:,:,-4:] = deep[:,:,-4:]
        banks.append(buf)
    with ThreadPoolExecutor(3) as pool:
        for start in range(0,len(files),12):
            for i,pair in enumerate(pool.map(decode,range(start,min(len(files),start+12))),start):
                for j,pixels in enumerate(pair):
                    lm.embed(encoder,pixels[None])
                    features = encoder.patch
                    n = len(features)
                    key = banks[j][i]
                    assert int((key[:,-1]>-5).sum())==n and features.shape[1]==384
                    shape = (pixels.shape[0]//14,pixels.shape[1]//14)
                    xy = lm.coordinates(shape,key.device)*math.sqrt(2*lm.POSITION_COST)
                    assert (key[:n,-4:-2]-xy).abs().max()<.0005
                    key[:n,:-4] = features.half()
            if start%60==0:
                print("bank",i+1,round(monotonic()-started,1),flush=True)
    unique = distinct(uid)
    x = ref.descriptions[unique]
    ranked = (x@x.T).fill_diagonal_(-torch.inf).topk(lm.NEIGHBORS).indices.tolist()
    indices = [(i,[unique[j] for j in ids]) for i,ids in zip(unique,ranked,strict=True)]
    assert all(i not in ids for i,ids in indices)
    scales = []
    for a,b in zip(desc,banks,strict=True):
        scales.append(scale_pair(a,b,indices))
        print("LOO",scales[-1],flush=True)
    path = target/"six.pt"
    tmp = target/"six.partial"
    torch.save([b.cpu() for b in banks],tmp)
    tmp.replace(path)
    meta = dict(config=config,templates=len(unique),scales=scales,sha=digest(path),
                bytes=path.stat().st_size,seconds=monotonic()-started)
    write(fit_path,meta)
    return banks,meta
