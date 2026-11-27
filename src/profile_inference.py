"""Time the frozen stage-three baseline on its original opaque inputs, one product per process."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np
import torch

from baseline import load_model
from omni_ad import load_rgb
from predict import display_polygons


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.inference_mode()
def measure(model, path, detailed, threshold, *, read_image=load_rgb):
    segments = {}
    device = model.device
    sync(device)
    start = previous = perf_counter()

    def mark(name, gpu=False):
        nonlocal previous
        if gpu:
            sync(device)
        now = perf_counter()
        segments[name] = (now - previous) * 1000
        previous = now

    image = read_image(path)
    if detailed:
        mark("read_decode")
        tensor, resized = model.prepare_image(image)
        mark("resize_prepare")
        tensor = tensor.to(device)
        mark("transfer_to_device", gpu=True)
        features = model.extract_features(tensor)
        mark("features", gpu=True)
        score, amap = model.score_image(features, resized, image.size)
        mark("score_restore_to_host", gpu=True)
    else:
        score, amap = model.predict(image)
    polygons = display_polygons(image, score, amap, threshold, path.name)
    if detailed:
        mark("validate_contours")
    sync(device)
    row = {"image": path.name, "size": list(image.size), "ms": (perf_counter() - start) * 1000}
    if detailed:
        row["segments_ms"] = segments
    return row, (score, amap, polygons)


def verify(reference_dir, reference, path, output):
    score, amap, polygons = output
    expected = reference[f"test/{path.name}"]
    np.testing.assert_allclose(score, expected["anomaly_score"], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(amap, np.load(reference_dir / expected["anomaly_map"]), rtol=1e-6, atol=1e-6)
    display = reference_dir / "display" / f"{path.stem}.json"
    if polygons != json.loads(display.read_text(encoding="utf-8")):
        raise ValueError(f"Display polygons changed for {path.name}")


def gpu_status():
    result = subprocess.run(["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.free",
                             "--format=csv,noheader,nounits"], capture_output=True, text=True)
    return result.stdout.strip().splitlines()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, required=True, help="Product directory from run_stage3")
    parser.add_argument("--out", type=Path, required=True, help="New directory for results")
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    paths = sorted((args.case / "inputs").glob("*.png"))
    pred = args.case / "pred"
    reference = json.loads((pred / "pred.json").read_text(encoding="utf-8"))
    if not paths or {f"test/{p.name}" for p in paths} != set(reference):
        raise ValueError("Input files must match the saved baseline predictions")
    inference = json.loads((pred / "inference.json").read_text(encoding="utf-8"))
    threshold = inference["visualization_threshold"]
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    weights = args.case / "model" / "output.bin"
    start = perf_counter()
    model = load_model(weights, args.device)
    sync(model.device)
    load_ms = (perf_counter() - start) * 1000
    cold, _ = measure(model, paths[0], False, threshold)
    warmup_start = perf_counter()
    for path in paths:
        measure(model, path, False, threshold)
    warmup_ms = (perf_counter() - warmup_start) * 1000
    state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    samples, loads = [], []
    for repeat in range(args.repeats):
        if args.device == "cuda":
            loads.append(gpu_status())
        offset = repeat % len(paths)
        for index, path in enumerate(paths[offset:] + paths[:offset]):
            for mode in range(2):
                detailed = (repeat + index + mode) % 2 == 1
                row, output = measure(model, path, detailed, threshold)
                row.update(repeat=repeat + 1, mode="segments" if detailed else "normal")
                if repeat == 0:
                    verify(pred, reference, path, output)
                samples.append(row)
        print(f"{args.case.name}: finished repeat {repeat + 1}/{args.repeats}", flush=True)
    # Time actual per-image output files separately from inference, on this output filesystem.
    writes = []
    (args.out / "write_sample").mkdir()
    for path in paths:
        _, (_, amap, polygons) = measure(model, path, False, threshold)
        dest = args.out / "write_sample" / path.stem
        start = perf_counter()
        np.save(dest.with_suffix(".npy"), amap, allow_pickle=False)
        dest.with_suffix(".json").write_text(json.dumps(polygons), encoding="utf-8")
        writes.append({"image": path.name, "ms": (perf_counter() - start) * 1000})
    if not all(torch.equal(value.detach().cpu(), state[key]) for key, value in model.state_dict().items()):
        raise RuntimeError("Inference changed the fitted model")
    result = {
        "product": args.case.name, "source_run": str(args.case), "device": args.device,
        "torch": str(torch.__version__), "cuda_visible_devices": os.getenv("CUDA_VISIBLE_DEVICES"),
        "gpu": torch.cuda.get_device_name() if args.device == "cuda" else None,
        "gpu_snapshots_index_utilization_free_mib": loads, "model_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
        "model_load_ms": load_ms, "first_image": cold, "warmup_images": len(paths), "warmup_ms": warmup_ms,
        "repeats_per_image_per_mode": args.repeats, "timing": "decode through polygons; writes separate",
        "outputs_checked_both_modes": len(paths), "state_unchanged": True,
        "samples": samples, "sample_map_and_polygon_write_ms": writes,
    }
    (args.out / "timings.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
