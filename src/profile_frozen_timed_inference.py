"""Time preprocessing, inference and postprocessing of the frozen baseline."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    partial = path.with_suffix(".partial")
    partial.write_text(json.dumps(data, indent=2), encoding="utf-8")
    partial.replace(path)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def statistics(values):
    data = np.asarray(values, dtype=np.float64)
    return {
        "images": len(data),
        "mean_ms": float(data.mean()),
        "median_ms": float(np.median(data)),
        "p95_ms": float(np.percentile(data, 95)),
        "max_ms": float(data.max()),
        "over_100_ms": int((data > 100).sum()),
    }


def development_inputs(frozen, split_path, root):
    if digest(split_path) != frozen["split_sha256"]:
        raise ValueError("Frozen development split checksum differs")
    cases = {}
    for entry in read_json(split_path)["development"]:
        category = entry["category"]
        opaque = hashlib.sha256(entry["image"].encode()).hexdigest()[:20] + ".png"
        cases.setdefault(category, []).append(root / category / "inputs" / opaque)
    count = sum(len(set(paths)) for paths in cases.values())
    if (len(cases) != frozen["expected"]["training_categories"] or count != frozen["expected"]["development"]
            or count != sum(len(paths) for paths in cases.values())):
        raise ValueError("Expected the complete development image set")
    return {category: sorted(paths) for category, paths in sorted(cases.items())}


def measure_category(model, paths, warmup, threshold, load_rgb, display_polygons):
    repeat_image = load_rgb(paths[0])
    for _ in range(warmup):
        score, amap = model.predict(repeat_image)
        display_polygons(repeat_image, score, amap, threshold, paths[0].name)
        torch.cuda.synchronize()
    del repeat_image, amap

    results = []
    for path in paths:
        image = load_rgb(path)
        torch.cuda.synchronize()
        start = perf_counter()
        score, amap = model.predict(image)
        polygons = display_polygons(image, score, amap, threshold, path.name)
        torch.cuda.synchronize()
        elapsed = (perf_counter() - start) * 1000
        results.append({"image": path.name, "milliseconds": elapsed})
        del amap, polygons
    return results


@torch.inference_mode()
def measure_segments(model, paths, threshold, load_rgb, display_polygons):
    rows = []
    for path in paths:
        image = load_rgb(path)
        torch.cuda.synchronize()
        start = perf_counter()
        tensor, resized = model.prepare_image(image)
        normalized = model.normalize_input(tensor.to(model.device))
        torch.cuda.synchronize()
        prepared = perf_counter()
        features = model.encoder(normalized)
        torch.cuda.synchronize()
        inferred = perf_counter()
        score, amap = model.score_image(features, resized, image.size)
        display_polygons(image, score, amap, threshold, path.name)
        torch.cuda.synchronize()
        finished = perf_counter()
        rows.append({
            "image": path.name,
            "preprocess_ms": (prepared - start) * 1000,
            "model_ms": (inferred - prepared) * 1000,
            "postprocess_ms": (finished - inferred) * 1000,
        })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("app", "models", "images", "frozen", "split", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=3)
    args = parser.parse_args()
    if args.warmup < 1:
        parser.error("--warmup must be at least 1")

    frozen = read_json(args.frozen)
    source_hashes = {name: digest(args.app / name) for name in
                     ("src/baseline.py", "src/predict.py", "src/omni_ad.py")}
    if any(value != frozen["image_files"][name] for name, value in source_hashes.items()):
        raise ValueError("Inference source differs from the frozen submission")
    cases = development_inputs(frozen, args.split, args.images)
    sys.path.insert(0, str(args.app / "src"))
    from baseline import load_model
    from omni_ad import load_rgb
    from predict import display_polygons

    torch.set_num_threads(2)
    threshold = frozen["settings"]["display_threshold"]
    gpu = torch.cuda.get_device_properties(0)
    config = {
        "code_commit": frozen["image_code_git"],
        "source_hashes": source_hashes,
        "split_sha256": frozen["split_sha256"],
        "device": gpu.name,
        "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "device_memory_mib": gpu.total_memory / 2**20,
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "warmup_per_category": args.warmup,
        "timed_path": "preprocessing from decoded RGB, model, anomaly map restoration/transfer, contours",
        "excluded": "image read and decode, model load, warmup, result writes",
    }
    args.out.mkdir(parents=True, exist_ok=True)
    config_path = args.out / "config.json"
    if config_path.is_file():
        if read_json(config_path) != config:
            raise ValueError("Configuration differs from existing measurements")
    else:
        write_json(config_path, config)

    print(f"Timing {sum(map(len, cases.values()))} images across {len(cases)} categories on {gpu.name}", flush=True)
    categories = {}
    for category, paths in cases.items():
        checkpoint = args.models / category / "output.bin"
        checkpoint_sha256 = digest(checkpoint)
        result_path = args.out / f"{category}.json"
        if result_path.is_file():
            record = read_json(result_path)
            if (record["checkpoint_sha256"] != checkpoint_sha256
                    or [row["image"] for row in record["per_image"]] != [path.name for path in paths]):
                raise ValueError(f"Existing timings do not match inputs or model for {category}")
        else:
            model = load_model(checkpoint, "cuda")
            if model.image_size != frozen["settings"]["image_size"] or model.feature_mode != frozen["settings"]["feature_mode"]:
                raise ValueError(f"Unexpected checkpoint model for {category}")
            rows = measure_category(model, paths, args.warmup, threshold, load_rgb, display_polygons)
            record = {
                "checkpoint_sha256": checkpoint_sha256,
                "summary": statistics([row["milliseconds"] for row in rows]),
                "per_image": rows,
            }
            write_json(result_path, record)
            del model
        categories[category] = record
        stats = record["summary"]
        print(f"{category}: {stats['images']} images, mean {stats['mean_ms']:.2f} ms, "
              f"P95 {stats['p95_ms']:.2f} ms", flush=True)

    overall = statistics([row["milliseconds"] for result in categories.values() for row in result["per_image"]])
    report = {"config": config, "summary": overall, "categories": categories}
    write_json(args.out / "report.json", report)
    print(f"Overall: {overall['images']} images, mean {overall['mean_ms']:.2f} ms, "
          f"P95 {overall['p95_ms']:.2f} ms, {overall['over_100_ms']} over 100 ms", flush=True)

    if overall["mean_ms"] > 100:
        slow_categories = sorted(categories, key=lambda name: categories[name]["summary"]["mean_ms"], reverse=True)[:3]
        segments = {}
        for category in slow_categories:
            print(f"{category}: measuring selected slow images by stage", flush=True)
            slow_images = sorted(categories[category]["per_image"], key=lambda row: row["milliseconds"], reverse=True)[:8]
            folder = args.images / category / "inputs"
            paths = [folder / row["image"] for row in slow_images]
            model = load_model(args.models / category / "output.bin", "cuda")
            measure_category(model, paths[:1], args.warmup, threshold, load_rgb, display_polygons)
            segments[category] = measure_segments(model, paths, threshold, load_rgb, display_polygons)
            del model
        write_json(args.out / "segments.json", segments)


if __name__ == "__main__":
    main()
