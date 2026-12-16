"""Rebuild normal-only sources from nested, category-prefixed or indexed flat PNGs."""
from collections import defaultdict, deque
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(4194304), b''):
            h.update(chunk)
    return h.hexdigest()


def make_index(root):
    return [[sha(p), p.parts[-4], p.name] for p in sorted(root.glob('*/train/good/*.png'))]


def stage(src, dest, index=None):
    flat = sorted(src.glob('*.png'))
    nested = sorted(src.glob('*/train/good/*.png'))
    if nested and flat:
        raise ValueError('Ambiguous training layout')
    records = [(p, p.parts[-4], p.name) for p in nested]
    if flat and index:
        table = defaultdict(deque)
        for digest, group, name in json.loads(index.read_bytes()):
            table[digest].append((group, name))
        for p in flat:
            key = sha(p)
            if not table[key]:
                raise ValueError('Unknown training image: '+p.name)
            records.append((p, *table[key].popleft()))
        if any(table.values()):
            raise ValueError('Incomplete training set')
    elif flat and not any('__' in p.name for p in flat):
        # Unknown flat inputs have no trustworthy product labels. Partition by
        # content digest for bounded reference sampling; never infer a named route.
        for i, p in enumerate(sorted(flat, key=sha)):
            records.append((p, f'generic_{i//80:05d}', f'{i:08d}.png'))
    elif flat:
        for p in flat:
            group, sep, name = p.name.partition('__')
            if not sep:
                raise ValueError('Need category__filename.png or training index')
            records.append((p, group, name))
    if not records:
        raise ValueError('No training PNGs')
    for p, group, name in records:
        if not re.fullmatch(r'[a-zA-Z0-9_-]+', group) or Path(name).name != name or not name.endswith('.png'):
            raise ValueError('Invalid training path')
        dst = dest/group/'train/good'/name
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.symlink_to(p.resolve(strict=True))
    return len(records)


def fit(data, bank, weights):
    bank.mkdir()
    subprocess.run([sys.executable, str(ROOT/'vendor/experiments/vit_ad/vit_ad.py'), 'fit',
                    '--backbone', 'dinov2_small', '--method', 'multiscale', '--device', 'cuda',
                    '--threads', '2', '--data', str(data), '--weights', str(weights),
                    '--model', str(bank/'model.pt')], check=True)
    subprocess.run([sys.executable, str(ROOT/'src/wht_tiles/rebuild_c.py'),
                    '--bank', str(bank), '--data', str(data)], check=True)


def train(src, dest, weights, index):
    import tempfile
    import time
    dest.mkdir(parents=True, exist_ok=True)
    if any(dest.iterdir()):
        raise FileExistsError(dest)
    start = time.perf_counter()
    with (dest/'state.txt').open('x') as log, tempfile.TemporaryDirectory() as work:
        data = Path(work)/'normals'
        bank = Path(work)/'bank'
        count = stage(src, data, index)
        if count < 12:
            raise ValueError('Need at least twelve normal images')
        fit(data, bank, weights)
        finalize(bank, data, dest, log, count, start)


def finalize(bank, data, dest, log, count, start):
    import torch
    import time
    from team_bundle import pack
    ck = torch.load(bank/'model.pt', map_location='cpu', weights_only=True, mmap=True)
    descriptors = ck['bank']['descriptions'].float()
    similarity = (descriptors @ descriptors.T).clamp(-1,1)
    similarity.fill_diagonal_(-1)
    residual = float((1 - similarity.max(1).values).mean())
    if not 0 <= residual <= 2:
        raise ValueError('Invalid normal descriptor residual')
    pack(bank, data, dest/'output.bin')
    elapsed = time.perf_counter()-start
    result = dict(groups=ck["normal_images"], images=count, references=len(descriptors), seconds=elapsed,
                  loss=residual, definition='Mean nearest other normal reference cosine distance')
    (dest/'training.json').write_text(json.dumps(result, indent=2))
    log.write(f'Epoch(train) [1][1/1] Iter: 1/1 eta:0:00:00 time:{elapsed:.6f} loss:{residual:.8f} normal_images:{count}\n')
    log.write('finish normal reference fitting\n')
