"""Assemble the competition Docker build inputs from a checkout and supplied assets."""

import argparse
import json
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import tarfile


WEIGHTS = {
    "resnet18": ("resnet18-f37072fd.pth", "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"),
    "dinov2_vits14": ("dinov2_vits14_pretrain.pth", "b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9"),
}
RELEASE = {
    "eval_offline.py": "7940bf7d2600574ce835406cd115ff540f65d555f71b51c36ee7573dd1c04f60",
    "metrics.py": "446eedfbef54149b635892fabab068b065054ee963c81412e93284d6d4ab1c37",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", choices=WEIGHTS, default="resnet18")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--official-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    files = {p: root / p for p in (".dockerignore", "docker/Dockerfile", "docker/start.sh", "docker/requirements.txt",
                                    "src/platform_entry.py", "src/train.py", "src/predict.py", "src/baseline.py", "src/omni_ad.py", "src/vit_ad.py")}
    weight_name, weight_sha256 = WEIGHTS[args.backbone]
    files["pretrained/" + weight_name] = args.weights
    for name in ("eval_offline.py", "metrics.py"):
        files["赛事资料/官方离线评测脚本/" + name] = args.official_dir / name
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("xb") as destination:
        try:
            with tarfile.open(fileobj=destination, mode="w") as archive:
                for name, path in files.items():
                    data = path.read_bytes()
                    expected = weight_sha256 if name == "pretrained/" + weight_name else RELEASE.get(Path(name).name)
                    if expected and sha256(data).hexdigest() != expected:
                        raise ValueError(f"Unexpected release asset: {name}")
                    if not expected:
                        data = data.replace(b"\r\n", b"\n")
                    info = tarfile.TarInfo(name)
                    info.size = len(data)
                    if info.name.endswith(".sh"):
                        info.mode = 0o755
                    archive.addfile(info, BytesIO(data))
                manifest = json.dumps(dict(backbone=args.backbone, filename=weight_name, sha256=weight_sha256)).encode()
                info = tarfile.TarInfo("pretrained/weights.json")
                info.size = len(manifest)
                archive.addfile(info, BytesIO(manifest))
        except BaseException:
            destination.close()
            args.out.unlink()
            raise
    print(f"{len(files)} files, {args.out.stat().st_size} bytes, SHA256 {sha256(args.out.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
