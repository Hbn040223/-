"""Isolate CPU refinement on real RGB with deterministic placeholder feature maps."""
from pathlib import Path
from time import perf_counter
import json
import sys
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src/wht_tiles'))
import fast_c
import stable_maps
import surface_maps


def measure(group, data, key):
    path = sorted((data/group/'train/good').glob('*.png'))[0]
    with Image.open(path) as image:
        rgb = np.array(image.convert('RGB'))
    rng = np.random.default_rng(7)
    base = rng.random(rgb.shape[:2], dtype=np.float32)
    tile = rng.random(base.shape, dtype=np.float32)
    parts = (0.5, group, base, rgb, None, None, None, [])
    if group == 'capacitor1':
        original = lambda: surface_maps.updated(parts, base, 'pit_soft')
        fast = lambda: fast_c.selected(base, {'pit': fast_c.pit(rgb)}, 'pit_soft')
    else:
        original = lambda: surface_maps.baseline(None, parts, key)
        fast = lambda: fast_c.primary(None, parts, key)
    times = [[], []]
    with patch.object(stable_maps, 'local_map', side_effect=lambda *a: tile.copy()):
        np.testing.assert_array_equal(original(), fast())
        for i in range(12):
            for j in (i%2, 1-i%2):
                start = perf_counter()
                out = (original, fast)[j]()
                times[j].append((perf_counter()-start)*1000)
                del out
    return dict(group=group, shape=base.shape, ref_ms=float(np.median(times[0])),
                fast_ms=float(np.median(times[1])), samples_ms=times)


if __name__ == '__main__':
    cv2.setNumThreads(1)
    for group, key in [('button1','fusion'), ('capacitor1','pit_soft'), ('ceramic_wafer','dark')]:
        print(json.dumps(measure(group, Path(sys.argv[1]), key)), flush=True)
