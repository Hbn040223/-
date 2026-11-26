"""Run a baseline training, inference and official offline evaluation experiment."""

import argparse
from hashlib import sha256
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--official-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/stage3_cpu.json"))
    parser.add_argument("--reference-run", type=Path, help="Use fitted checkpoints from this run")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if config["seed"] != 0:
        raise ValueError("This baseline fixes torch seed=0")
    development_limit = config["development_images_per_label"]
    train_limit = config["train_images_per_category"]
    feature_mode = config.get("feature_mode", "layer2")
    if development_limit < 0 or train_limit < 0:
        raise ValueError("Image limits must be nonnegative (0 selects all images)")
    split = json.loads(args.split.read_text(encoding="utf-8"))
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    source_files = [*Path("src").glob("*.py"), args.config,
                    args.official_dir / "eval_offline.py", args.official_dir / "metrics.py", args.split,
                    args.weights]
    source_files.extend(path for path in Path("docker").rglob("*") if path.is_file())
    hashes = {str(path): sha256(path.read_bytes()).hexdigest() for path in source_files}
    (args.out / "source_hashes.json").write_text(json.dumps(hashes, ensure_ascii=False, indent=2), encoding="utf-8")
    packages = ("torch", "torchvision", "numpy", "pillow", "scipy", "scikit-image", "scikit-learn", "pandas", "opencv-python", "opencv-python-headless", "psutil")
    versions = {}
    for name in packages:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    environment_record = {"python": sys.version, "platform": platform.platform(),
                          "packages": versions}
    (args.out / "environment.json").write_text(json.dumps(environment_record, indent=2), encoding="utf-8")
    environment = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")

    def run(script, *arguments):
        command = [sys.executable, str(Path(__file__).parent / script), *map(str, arguments)]
        with (args.out / "commands.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps(command, ensure_ascii=False) + "\n")
        subprocess.run(command, check=True, env=environment)

    for category in config["categories"]:
        print(f"Starting {category}", flush=True)
        folder = args.out / category
        folder.mkdir()
        selected = []
        for label in (0, 1):
            candidates = sorted((row for row in split["development"] if row["category"] == category and row["label"] == label), key=lambda row: row["image"])
            if len(candidates) < max(1, development_limit):
                raise ValueError(f"Insufficient development examples for {category}, label={label}")
            selected.extend(candidates[:development_limit] if development_limit else candidates)
        manifest = [{**row, "id": sha256(row["image"].encode()).hexdigest()[:20]} for row in selected]
        (folder / "selection.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        (folder / "inputs").mkdir()
        for row in manifest:
            shutil.copy2(args.data_root / row["image"], folder / "inputs" / f"{row['id']}.png")
        train_dir = args.data_root / category / "train" / "good"
        if args.reference_run:
            reference = args.reference_run / category / "model"
            metadata = json.loads((reference / "training.json").read_text(encoding="utf-8"))
            normal_names = [path.name for path in sorted(train_dir.glob("*.png"))]
            if train_limit:
                normal_names = normal_names[:train_limit]
            if (metadata["image_size"] != config["image_size"]
                    or metadata["device"] != config["device"]
                    or metadata.get("feature_mode", "layer2") != feature_mode
                    or metadata["weights_sha256"] != hashes[str(args.weights)]
                    or [Path(name).name for name in metadata["normal_images"]] != normal_names):
                raise ValueError(f"Reference checkpoint training settings differ for {category}")
            target = folder / "model"
            target.mkdir()
            for name in ("output.bin", "training.json", "state.txt"):
                shutil.copy2(reference / name, target / name)
            checkpoint = target / "output.bin"
            reuse = {"source": str(reference.resolve()), "sha256": sha256(checkpoint.read_bytes()).hexdigest()}
            (target / "reference.json").write_text(json.dumps(reuse, ensure_ascii=False, indent=2), encoding="utf-8")
        else:
            run("train.py", "--train-dir", train_dir, "--weights", args.weights,
                "--out", folder / "model", "--limit", train_limit,
                "--image-size", config["image_size"], "--device", config["device"],
                "--feature-mode", feature_mode)
        run("predict.py", "--model", folder / "model" / "output.bin", "--images", folder / "inputs",
            "--out", folder / "pred", "--device", config["device"], "--threshold", config["visualization_threshold"])
        run("evaluate_offline.py", "--data-root", args.data_root, "--manifest", folder / "selection.json",
            "--pred", folder / "pred", "--official-dir", args.official_dir, "--out", folder / "evaluation")
    print(f"Stage 3 run completed: {args.out}")


if __name__ == "__main__":
    main()
