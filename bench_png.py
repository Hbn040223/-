"""Check PNG RGB decoding candidates on identical in-memory development inputs."""
from io import BytesIO
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent/'src'))
from omni_ad import decode_team_png as opencv
import argparse
import json
from time import perf_counter

import cv2
import numpy as np
from PIL import Image


def pillow(data):
    with Image.open(BytesIO(data)) as image:
        return image.convert('RGB')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('images', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    with args.output.open('x') as out:
        for i,p in enumerate(sorted(args.images.glob('*.png'))):
            data = p.read_bytes()
            elapsed, arrays = {}, {}
            for k in (i%2, 1-i%2):
                start = perf_counter()
                arrays[k] = np.asarray((pillow, opencv)[k](data))
                elapsed[k] = 1000*(perf_counter()-start)
            print(json.dumps(dict(pil=elapsed[0], cv=elapsed[1], bits=data[24], color=data[25],
                                  equal=np.array_equal(arrays[0], arrays[1]))),file=out,flush=True)


if __name__ == '__main__':
    main()
