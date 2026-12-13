"""Validate a compact server-side template tree for runtime_c --data."""
import argparse
import hashlib
from pathlib import Path
import shutil
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent/'src/wht_tiles'))
from focus_maps import LABEL, normal_prints


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('data', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    folder = Path(LABEL)/'train/good'
    files = sorted((args.data/folder).glob('*.png'))
    if len(files) != 6:
        raise ValueError('Expected six normal nameplate templates')
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/folder).mkdir(parents=True)
    hashes = []
    for src in files:
        relative = folder/src.name
        dst = args.output/relative
        shutil.copyfile(src, dst)
        digest = hashlib.sha256(src.read_bytes()).hexdigest()
        if hashlib.sha256(dst.read_bytes()).hexdigest() != digest:
            raise ValueError(relative)
        hashes.append(f'{digest}  {relative.as_posix()}\n')
    for original, compact in zip(normal_prints(args.data), normal_prints(args.output)):
        if original is None or compact is None:
            raise ValueError('Failed to decode template')
        np.testing.assert_array_equal(original, compact)
    (args.output/'SHA256SUMS').write_text(''.join(hashes))
    print('Verified six equal decoded templates')


if __name__ == '__main__':
    main()
