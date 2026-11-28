"""Exercise the packaged Linux launcher and train/reload contract without a container daemon."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile

import numpy as np


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("context", "data-root", "split", "reference", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    fs = out / "rootfs"
    package = fs / "opt/qzb"
    with tarfile.open(args.context) as archive:
        for entry in archive:
            if not entry.isfile() or Path(entry.name).is_absolute() or ".." in Path(entry.name).parts:
                raise ValueError(f"Invalid build input {entry.name}")
            target = package / entry.name
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as f:
                shutil.copyfileobj(archive.extractfile(entry), f)
    launcher = fs / "home/apps/ats-reasoning-tool"
    launcher.parent.mkdir(parents=True)
    launcher.symlink_to(package / "docker", target_is_directory=True)
    env = dict(os.environ, PATH=str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"])
    inp, train_out, display = out / "input", out / "train-output", out / "output"
    train = inp / "original/input_data/images/train"
    train.mkdir(parents=True)
    data = args.data_root / "webbing"
    for p in (data / "train/good").glob("*.png"):
        os.link(p, train / p.name)
    subprocess.run([sys.executable, str(package / "src/platform_entry.py"), "train", "--device", "cuda",
                    "--input", str(inp), "--output", str(train_out),
                    "--weights", str(package/"pretrained/resnet18-f37072fd.pth")], check=True, env=env)
    state = (train_out/"state.txt").read_text()
    assert "Epoch(train)" in state and "finish" in state.splitlines()[-1]
    (inp/"model").mkdir()
    shutil.copyfile(train_out/"output.bin", inp/"model/output.bin")
    (inp/"imgs").mkdir()
    selected = [r for r in read(args.split)["development"] if r["category"] == "webbing"]
    for r in selected:
        name = sha256(r["image"].encode()).hexdigest()[:20] + ".png"
        os.link(args.data_root / r["image"], inp/"imgs"/name)
    param = dict(algorithmType=103, modelPath="/model/output.bin", imagePath="/imgs/", platType=2)
    (inp/"param.json").write_text(json.dumps(param))
    subprocess.run(["sh", "start.sh", str(inp), str(display)], cwd=launcher, env=env, check=True)
    pred, ref = read(inp/"pred/pred.json"), read(args.reference/"pred.json")
    assert len(selected) == len(pred) == 3 and set(pred) == set(ref)
    for key, value in pred.items():
        stem = Path(key).stem
        assert value["anomaly_score"] == ref[key]["anomaly_score"]
        amap = np.load(inp/"pred"/value["anomaly_map"], allow_pickle=False)
        assert np.array_equal(amap, np.load(args.reference/ref[key]["anomaly_map"], allow_pickle=False))
        assert read(display/(stem+".json")) == read(args.reference/"display"/(stem+".json"))
    log = (display/"reasoning.log").read_text().splitlines()
    assert log[0] == "reasoning start" and log[-1] == "reasoning close success"
    assert sum("algRunTime=" in s and "sdkRunTime=" in s for s in log) == 3
    param["algorithmType"] = 0
    (inp/"param.json").write_text(json.dumps(param))
    bad = out/"invalid-parameter-output"
    result = subprocess.run(["sh", "start.sh", str(inp), str(bad)], cwd=launcher, env=env, capture_output=True)
    error = (bad/"reasoning.log").read_text()
    assert result.returncode and "reasoning error, code=" in error and "reasoning close success" not in error
    (inp/"param.json").write_text(json.dumps(dict(param, algorithmType=103)))
    report = dict(context_sha256=sha256(args.context.read_bytes()).hexdigest(), category="webbing",
                  device="cuda", train_images=len(list(train.glob("*.png"))), matched=len(pred),
                  exact_scores_maps_and_polygons=True, model_state_unchanged=read(inp/"pred/inference.json")["state_unchanged"],
                  state_log_complete=True, success_log_complete=True, invalid_param_logged=True,
                  invalid_param_exit=result.returncode, real_container=False)
    assert report["model_state_unchanged"]
    (out/"verification.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
