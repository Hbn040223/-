"""Decode and inspect every PNG in the Omni-AD-30 release."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

from PIL import Image

from omni_ad import evaluation_samples, training_images


def inspect_png(path: Path, root: Path) -> dict:
    relative = path.relative_to(root)
    result = {"path": relative.as_posix()}
    try:
        content = path.read_bytes()
        with Image.open(BytesIO(content)) as image:
            image.load()
            if image.format != "PNG":
                raise ValueError(f"PNG filename contains {image.format} data")
            result.update(width=image.width, height=image.height, mode=image.mode)
            if relative.parts[1] == "ground_truth":
                histogram = image.convert("L").histogram()
                result.update(
                    foreground=sum(histogram[1:]),
                    grayscale_values=[value for value, count in enumerate(histogram) if count],
                )
            else:
                result["sha256"] = sha256(content).hexdigest()
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        result["error"] = str(exc)
    return result


def audit(root: Path) -> dict:
    categories = sorted(path.name for path in root.iterdir() if path.is_dir())
    files = sorted(path for path in root.rglob("*.png") if path.is_file())
    with ThreadPoolExecutor(max_workers=4) as pool:
        records = {item["path"]: item for item in pool.map(lambda path: inspect_png(path, root), files)}
    problems = [f"{key}: {record['error']}" for key, record in records.items() if "error" in record]
    train_paths = []
    test_samples = []
    tracked = set()
    for category in categories:
        try:
            train = training_images(root, category)
            evaluation = evaluation_samples(root, category)
        except (OSError, ValueError) as exc:
            problems.append(str(exc))
            continue
        for path in train:
            train_paths.append(path.relative_to(root).as_posix())
        for sample in evaluation:
            path = sample.image_path.relative_to(root).as_posix()
            tracked.add(path)
            mask = sample.mask_path.relative_to(root).as_posix() if sample.mask_path else None
            test_samples.append({"image": path, "mask": mask, "category": category, "defect": sample.defect, "label": sample.label})
            if mask is None:
                continue
            tracked.add(mask)
            image_info, mask_info = records[path], records[mask]
            if "error" in image_info or "error" in mask_info:
                continue
            if (image_info["width"], image_info["height"]) != (mask_info["width"], mask_info["height"]):
                problems.append(f"Image/mask size mismatch: {path} / {mask}")
            if not mask_info["foreground"]:
                problems.append(f"Empty defect mask: {mask}")
    for path in sorted(records.keys() - tracked - set(train_paths)):
        problems.append(f"PNG outside the indexed layout: {path}")
    if len(categories) != 30:
        problems.append(f"Expected 30 category directories, found {len(categories)}")
    return {"categories": categories, "training_images": train_paths, "test_samples": test_samples,
            "files": records, "issues": problems}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = audit(args.root.resolve(strict=True))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Decoded {len(result['files'])} files. Found {len(result['issues'])} issues. Audit: {args.output}")
    if result["issues"]:
        raise SystemExit(1)
