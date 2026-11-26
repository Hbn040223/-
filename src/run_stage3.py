"""Run the small CPU training/inference/official-evaluation experiment."""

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
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if config["seed"] != 0:
        raise ValueError("This baseline fixes torch seed=0")
    split = json.loads(args.split.read_text(encoding="utf-8"))
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    source_files = [*Path("src").glob("*.py"), args.config,
                    args.official_dir / "eval_offline.py", args.official_dir / "metrics.py", args.split]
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
        folder = args.out / category
        folder.mkdir()
        selected = []
        for label in (0, 1):
            candidates = sorted((row for row in split["development"] if row["category"] == category and row["label"] == label), key=lambda row: row["image"])
            selected.extend(candidates[:config["development_images_per_label"]])
        if len(selected) != 2 * config["development_images_per_label"]:
            raise ValueError(f"Insufficient development examples for {category}")
        manifest = [{**row, "id": sha256(row["image"].encode()).hexdigest()[:20]} for row in selected]
        (folder / "selection.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        (folder / "inputs").mkdir()
        for row in manifest:
            shutil.copy2(args.data_root / row["image"], folder / "inputs" / f"{row['id']}.png")
        run("train.py", "--train-dir", args.data_root / category / "train" / "good", "--weights", args.weights,
            "--out", folder / "model", "--limit", config["train_images_per_category"],
            "--image-size", config["image_size"], "--device", config["device"])
        run("predict.py", "--model", folder / "model" / "output.bin", "--images", folder / "inputs",
            "--out", folder / "pred", "--device", config["device"], "--threshold", config["visualization_threshold"])
        run("evaluate_offline.py", "--data-root", args.data_root, "--manifest", folder / "selection.json",
            "--pred", folder / "pred", "--official-dir", args.official_dir, "--out", folder / "evaluation")
    print(f"Stage 3 run completed: {args.out}")


if __name__ == "__main__":
    main()
