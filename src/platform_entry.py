"""Bridge the documented platform mounts to the training and inference CLIs."""

import argparse
import os
import json
from pathlib import Path
import subprocess
import sys

import torch


def mounted_path(value: str, input_dir: Path) -> Path:
    """Resolve paths such as /model/output.bin or /imgs inside the input mount."""
    if not isinstance(value, str) or not value:
        raise ValueError("Platform modelPath/imagePath must be nonempty strings")
    root = input_dir.resolve(strict=True)
    candidate = Path(value)
    if not candidate.is_relative_to(root):
        candidate = root / value.lstrip("/\\")
    candidate = candidate.resolve(strict=True)
    if not candidate.is_relative_to(root):
        raise ValueError(f"Input path escapes the input mount: {value}")
    return candidate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["train", "predict"])
    parser.add_argument("--input", type=Path, default=Path("/input"))
    parser.add_argument("--output", type=Path, default=Path("/output"))
    parser.add_argument("--weights", type=Path, default=Path("/opt/qzb/pretrained/resnet18-f37072fd.pth"))
    parser.add_argument("--device", choices=["cpu", "cuda"], help="Override the requested platform device for local checks")
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument('--backend', choices=['legacy', 'team-c'], default=os.getenv('QZB_BACKEND', 'legacy'))
    parser.add_argument('--index', type=Path, default=os.getenv('QZB_TRAIN_INDEX'))
    parser.add_argument('--operators', choices=['exact', 'triton', 'pipeline'], default=os.getenv('QZB_OPERATORS', 'pipeline'))
    args = parser.parse_args()
    if args.mode == "train":
        run(args)
        return
    args.output.mkdir(parents=True, exist_ok=True)
    log = args.output / "reasoning.log"
    log.write_text("reasoning start\n", encoding="utf-8")
    try:
        run(args)
    except Exception as exc:
        # predict.py records per-image failures itself once its processing loop starts.
        lines = log.read_text(encoding="utf-8").splitlines()
        if not lines or not lines[-1].startswith("reasoning error,"):
            with log.open("a", encoding="utf-8") as stream:
                stream.write(f"reasoning error, code=0x80100000, message={' '.join(str(exc).splitlines())}\n")
        raise


def run(args):
    scripts = Path(__file__).parent
    if args.mode == "train":
        device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
        if args.backend == 'team-c':
            if device != 'cuda' or not torch.cuda.is_available():
                raise RuntimeError('Team C training requires CUDA')
            from team_fit import train
            weights = args.weights
            if weights == Path('/opt/qzb/pretrained/resnet18-f37072fd.pth'):
                weights = weights.with_name('dinov2_vits14_pretrain.pth')
            train(args.input/'original/input_data/images/train', args.output, weights, args.index)
            return
        command = [sys.executable, str(scripts / "train.py"),
                   "--train-dir", str(args.input / "original/input_data/images/train"),
                   "--weights", str(args.weights), "--out", str(args.output),
                   "--image-size", str(args.image_size), "--device", device]
    else:
        param = json.loads((args.input / "param.json").read_text(encoding="utf-8"))
        if param.get("algorithmType") != 103:
            raise ValueError("This inference library requires algorithmType=103")
        if "platType" in param and "platTyppe" in param and param["platType"] != param["platTyppe"]:
            raise ValueError("Conflicting platType and platTyppe values")
        platform_type = param.get("platType", param.get("platTyppe", 2))
        if platform_type not in (1, 2):
            raise ValueError("platType must be 1 (CPU) or 2 (GPU)")
        device = args.device or ("cpu" if platform_type == 1 else "cuda")
        command = [sys.executable, str(scripts / "predict.py"),
                   "--model", str(mounted_path(param["modelPath"], args.input)),
                   "--images", str(mounted_path(param["imagePath"], args.input)),
                   "--out", str(args.input / "pred"), "--display-out", str(args.output),
                   "--threshold", str(param.get("cnnParam", {}).get("MinScore", "0.50")),
                   "--device", device]
        if args.backend == 'team-c':
            command.extend(['--team-mode', args.operators])
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("GPU execution requested, but CUDA is unavailable. Use --device cpu for a local CPU check.")
    subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
