"""Stage the fixed development split in a new native platform mount, leaving source data intact."""
import argparse
import json
from pathlib import Path
import os
import shutil


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path, help='directory with split.json and images/')
    parser.add_argument('model', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    split = json.loads((args.root/'split.json').read_bytes())
    paths = [r['image'] for r in split['development']]
    if len(paths)!=1760 or len(set(paths))!=len(paths) or set(paths).intersection(x['image'] for x in split['holdout']):
        raise ValueError('Unexpected development split')
    dest = args.output
    dest.mkdir(parents=True, exist_ok=False)
    (dest/'images').mkdir()
    (dest/'model').mkdir()
    model = args.model.resolve(strict=True)
    try:
        os.link(model, dest/'model/output.bin')
    except OSError:
        shutil.copyfile(model, dest/'model/output.bin')
    root = (args.root/'images').resolve(strict=True)
    for i, path in enumerate(paths):
        image = (root/path).resolve(strict=True)
        if not image.is_relative_to(root) or image.suffix != '.png':
            raise ValueError(path)
        (dest/'images'/f'{i:04d}.png').symlink_to(image)
    param = dict(algorithmType=103, platType=2, modelPath='/model/output.bin', imagePath='/images')
    (dest/'param.json').write_text(json.dumps(param))


if __name__ == '__main__':
    main()
