"""Streaming, checksummed Team C deployment archive. No pickle-based outer wrapper."""
import hashlib
import json
from pathlib import Path
import sys
import tarfile
import tempfile

from team_fit import sha, ROOT

sys.path.insert(0, str(ROOT/'src/wht_tiles'))
from runtime_c import FROZEN, RECIPE_HASH


def members(n):
    return ['model.pt', 'tiles.pt', 'references.json', 'frozen.json'] + [
        f'nameplate7/train/good/{i:06d}.png' for i in range(n)]


def pack(bank, data, dest):
    prints = sorted((data/'nameplate7/train/good').glob('*.png'))
    paths = [bank/'model.pt', bank/'tiles.pt', bank/'references.json', FROZEN, *prints]
    names = members(len(prints))
    manifest = dict(zip(names, map(sha, paths)))
    if manifest['frozen.json'] != RECIPE_HASH:
        raise ValueError('Recipe mismatch')
    with tempfile.TemporaryDirectory(dir=dest.parent) as work:
        tmp = Path(work)
        (tmp/'manifest.json').write_text(json.dumps(manifest))
        with tarfile.open(tmp/'out', 'w', dereference=True) as tar:
            tar.add(tmp/'manifest.json', 'manifest.json')
            for name, p in zip(names, paths):
                tar.add(p, name, recursive=False)
        dest.hardlink_to(tmp/'out')


def unpack(path, target):
    with tarfile.open(path, 'r:') as tar:
        first = tar.next()
        if not first or first.name != 'manifest.json' or not first.isfile() or first.size > 1000000:
            raise ValueError('Expected Team C manifest')
        manifest = json.load(tar.extractfile(first))
        if not isinstance(manifest, dict) or list(manifest) != members(len(manifest)-4):
            raise ValueError('Invalid model members')
        if manifest['frozen.json'] != RECIPE_HASH:
            raise ValueError('Unexpected recipe')
        for name, digest in manifest.items():
            item = tar.next()
            if not item or not item.isfile() or item.name != name:
                raise ValueError('Unexpected member: '+name)
            dst = target/name
            dst.parent.mkdir(parents=True, exist_ok=True)
            h = hashlib.sha256()
            with tar.extractfile(item) as stream, dst.open('xb') as out:
                for chunk in iter(lambda: stream.read(4194304), b''):
                    h.update(chunk)
                    out.write(chunk)
            if h.hexdigest() != digest:
                raise ValueError('Invalid checksum: '+name)
        if tar.next():
            raise ValueError('Trailing archive entries')


class TeamModel:
    image_size = 512

    def __init__(self, root, mode):
        from runtime_c import Runtime, setup
        from operators_c import Candidate
        setup()
        self.runtime = Runtime(root, root)
        self.worker = Candidate(self.runtime, mode)

    def predict(self, image):
        return self.worker.predict(image)

    def state_dict(self):
        # predict.py snapshots the encoder. Include version counters of all GPU banks
        # so an in-place update fails the same check without copying 4 GB per run.
        import torch
        rt = self.runtime
        bank = list(rt.bank) + [rt.projection]
        bank.extend(t for t in vars(rt.detector.matcher).values() if torch.is_tensor(t))
        state = rt.detector.encoder.state_dict()
        state['bank_versions'] = torch.tensor([t._version for t in bank])
        return state


def load_team(path, device, mode, stack):
    if device != 'cuda':
        raise ValueError('Team C requires CUDA')
    root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
    unpack(path, root)
    model = TeamModel(root, mode)
    stack.callback(model.worker.close)
    return model
