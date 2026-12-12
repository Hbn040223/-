"""Rebuild a frozen model without dev labels and compare the replay on the GPU."""
import argparse
import json
from pathlib import Path
import sys

import cv2
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from frozen_dense import FrozenDense
from gpu_blend import load_rgb, pixel_pr, resize, truth


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("categories", nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.cuda.set_per_process_memory_fraction(.10, 0)
    root = Path("../../..")
    sys.path.insert(0, str((root / "赛事资料/官方离线评测脚本").resolve()))
    import eval_offline as ev
    split = json.loads((root/"项目记录/第二阶段/验证划分.json").read_text(encoding="utf-8"))
    data = root/"runs/stage4/full30_v1/Omni-AD-30-release"
    report = json.loads(Path("reports/dino-dense/dense.json").read_text(encoding="utf-8"))
    for cat in args.categories:
        model = FrozenDense(cat, data / cat / "train/good")
        masks, maps = [], []
        for row in split["holdout"]:
            if row["category"] != cat:
                continue
            im = load_rgb(data / row["image"])
            score, heat = model.predict(im)
            assert 0 <= score <= 1 and heat.shape == (im.height, im.width)
            masks.append(truth(ev, data, row, heat.shape))
            maps.append(resize(ev, heat, masks[-1].shape))
        actual = pixel_pr(masks, maps)
        rec = report["categories"][cat]
        expected = rec["holdout"][rec["selected"]]
        delta = max(abs(v-expected[k]) for k, v in actual.items())
        print(cat, model.method, len(masks), actual, "max difference", delta, flush=True)
        assert len(masks) == rec["images"] and delta < 1e-5
        del model


if __name__ == "__main__":
    main()
