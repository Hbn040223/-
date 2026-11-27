"""Isolate map restoration and host export; validate a copy-free float32 export on ceramic_wafer."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from baseline import load_model
from omni_ad import load_rgb
from predict import display_polygons
from profile_inference import gpu_status, sync, verify


@torch.inference_mode()
def trial(model, path, threshold, mode, rgb=None):
    sync(model.device)
    start = perf_counter()
    image = load_rgb(path) if rgb is None else rgb
    decoded = perf_counter()
    stages = {}
    previous = decoded

    def mark(key):
        nonlocal previous
        sync(model.device)
        now = perf_counter()
        stages[key] = (now - previous) * 1000
        previous = now

    if mode == "baseline":
        score, amap = model.predict(image)
    else:
        features, (w, h) = model.encode(image)
        if mode == "segments":
            mark("prepare_and_encode")
        loc, whole = model.scoring_grids(features)
        crop = loc[:, :, :h, :w]
        if mode == "segments":
            mark("score_grids")
        restored = F.interpolate(crop, size=(image.height, image.width), mode="bilinear", align_corners=False)
        if mode == "segments":
            mark("restore_original")
        valid = whole[:, :, :h, :w].flatten()
        score = float(torch.topk(valid, max(1, valid.numel() // 100)).values.mean())
        if mode == "segments":
            mark("image_score")
        host = restored[0, 0].cpu()
        if mode == "segments":
            mark("transfer_map_to_cpu")
        amap = host.numpy().astype(np.float32, copy=mode != "no_copy")
        if mode == "segments":
            mark("numpy_export")
    polygons = display_polygons(image, score, amap, threshold, path.name)
    if mode == "segments":
        mark("validate_contours")
    sync(model.device)
    end = perf_counter()
    return (dict(image=path.name, mode=mode, file_ms=(end-start)*1000 if rgb is None else None,
                 rgb_ms=(end-decoded)*1000, stages=stages), (score, amap, polygons))


def equivalent(first, second):
    if first[0] != second[0] or not np.array_equal(first[1], second[1]) or first[2] != second[2]:
        raise ValueError("Score, map or display polygons differ")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("case", "selection", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    torch.set_num_threads(2)
    model = load_model(args.case / "model/output.bin", "cuda")
    if model.image_size != 256 or model.feature_mode != "layer2":
        raise ValueError("Expected frozen layer2 / 256 checkpoint")
    state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    pred = args.case / "pred"
    reference = json.loads((pred / "pred.json").read_text())
    threshold = json.loads((pred / "inference.json").read_text())["visualization_threshold"]
    paths = sorted((args.case / "inputs").glob("*.png"))
    if len(paths) != 113 or set(reference) != {"test/" + p.name for p in paths}:
        raise ValueError("Expected the complete 113-image ceramic development set")
    selection = json.loads(args.selection.read_text())["selection"]["ceramic_wafer"]
    panel = [args.case / "inputs" / r["image"] for r in selection]
    cached = {p: load_rgb(p) for p in panel}
    for p in panel:
        trial(model, p, threshold, "baseline", cached[p])
    samples, full, loads = [], [], []
    modes = ["baseline", "no_copy", "segments"]
    for repeat in range(12):
        loads.append(gpu_status())
        for i in range(len(panel)):
            path = panel[(i+repeat) % len(panel)]
            offset = (i+repeat) % len(modes)
            for mode in modes[offset:] + modes[:offset]:
                row, output = trial(model, path, threshold, mode, cached[path])
                if repeat == 0:
                    verify(pred, reference, path, output)
                samples.append(dict(row, repeat=repeat+1))
                del output
    print("Repeated RGB timings complete", flush=True)
    for i, path in enumerate(paths):
        if i % 16 == 0:
            loads.append(gpu_status())
        outputs = []
        for mode in (("baseline", "no_copy") if i % 2 == 0 else ("no_copy", "baseline")):
            row, output = trial(model, path, threshold, mode)
            full.append(row)
            outputs.append(output)
        equivalent(*outputs)
        del outputs, output
    if not all(torch.equal(v.cpu(), state[k]) for k, v in model.state_dict().items()):
        raise RuntimeError("Model state changed")
    args.out.write_text(json.dumps(dict(card=torch.cuda.get_device_name(), gpu_status=loads, torch=str(torch.__version__),
                                        panel=samples, full=full, bitwise_equal=len(paths), state_unchanged=True), indent=2))


if __name__ == "__main__":
    main()
