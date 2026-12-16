"""Prepare an isolated, allowlisted Team C build context without datasets or test labels."""
import argparse
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from team_fit import make_index, sha

EXPECTED = 'b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--normal-root', type=Path, help='Index */train/good/*.png for opaque flat training IDs')
    args = parser.parse_args()
    if sha(args.weights) != EXPECTED:
        raise ValueError('Wrong DINOv2 weights')
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    paths = ['docker/requirements.txt', 'docker/start.sh', 'reports/wht-surface-60/frozen.json']
    paths += ['src/'+n+'.py' for n in ('baseline','omni_ad','platform_entry','predict','team_bundle','team_fit')]
    paths += ['src/wht_tiles/'+n+'.py' for n in (
        'color_c','fast_c','focus_maps','operators_c','rebuild_c','runtime_c',
        'stable_maps','surface_maps','tile_bank','tiled_match')]
    paths += ['vendor/experiments/vit_ad/'+n+'.py' for n in ('vit_ad','local_match')]
    for path in paths:
        target = out/path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((ROOT/path).read_bytes().replace(b'\r\n', b'\n'))
    (out/'pretrained').mkdir()
    shutil.copyfile(args.weights, out/'pretrained/dinov2_vits14_pretrain.pth')
    docker = (ROOT/'docker/Dockerfile.team-c').read_text()
    if args.normal_root:
        rows = make_index(args.normal_root)
        if len(rows) < 12:
            raise ValueError('Not enough normal references')
        (out/'pretrained/train-index.json').write_text(json.dumps(rows))
        docker += '\nENV QZB_TRAIN_INDEX=/opt/qzb/pretrained/train-index.json\n'
    (out/'Dockerfile').write_text(docker)
    print('Prepared', out)


if __name__ == '__main__':
    main()
