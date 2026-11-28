"""Exercise the submitted files with the host NVIDIA driver and fresh platform mounts."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import sys
import time

import numpy as np

d = Path.cwd()
root = d/"checked/rootfs"
prior = d.parent/"platform_entry_v2/linux01"
def read(path):
    return json.loads(path.read_text())

evaluate_only = sys.argv[1:] == ["--evaluate-existing"]
measure_only = sys.argv[1:] == ["--measure-existing"]
if evaluate_only or measure_only:
    run = d/read(d/"gpu-verification.json")["run"]
    inp = run/"input"
else:
    run = Path(tempfile.mkdtemp(prefix="gpu-check-", dir=d))
    inp = run/"input"
    for name in ("original", "imgs"):
        shutil.copytree(prior/"input"/name, inp/name, copy_function=os.link)
    shutil.copyfile(prior/"input/param.json", inp/"param.json")
    (inp/"model").mkdir()
    train_out, display, probe = run/"train", run/"display", run/"probe"
    for directory in (train_out, display, probe):
        directory.mkdir()
rows = subprocess.check_output(["nvidia-smi", "--query-gpu=uuid,memory.free,name", "--format=csv,noheader,nounits"], text=True)
uuid, free, gpu = max(([v.strip() for v in line.split(",", 2)] for line in rows.splitlines()),
                      key=lambda row: int(row[1]))
print("GPU", gpu, "free MiB", free, flush=True)
bind = []
libraries = subprocess.check_output(["nvidia-container-cli", "list", "-l"], text=True).splitlines()
for filename in libraries:
    p = Path(filename)
    if not p.name.startswith(("libcuda.", "libnvidia-ml.", "libnvidia-ptxjitcompiler.", "libnvidia-gpucomp.",
                              "libnvidia-nvvm.", "libcudadebugger.")):
        continue
    header = subprocess.check_output(["readelf", "-d", str(p)], text=True)
    names = {p.name, *re.findall(r"Library soname: \[(.*?)\]", header)}
    for name in names:
        bind += ["-b", f"{p}:/usr/lib/x86_64-linux-gnu/{name}"]
env = dict(os.environ, LD_LIBRARY_PATH=str(d/"tools/root/usr/lib/x86_64-linux-gnu"), PROOT_NO_SECCOMP="1")
def guest(commands, output, work="/opt/qzb", measure=False):
    args = [str(d/"tools/root/usr/bin/proot"), "-r", str(root), "-w", work, "-b", "/dev",
                    "-b", "/proc", "-b", "/sys", "-b", f"{inp}:/input", "-b", f"{output}:/output", *bind,
                    "/usr/bin/env", "-i", "PATH=/usr/local/bin:/usr/bin:/bin", "HOME=/tmp",
                    "PYTHONDONTWRITEBYTECODE=1", "LC_ALL=C.UTF-8", "OMP_NUM_THREADS=2", "MKL_NUM_THREADS=2",
                    f"CUDA_VISIBLE_DEVICES={uuid}", "LD_LIBRARY_PATH=/usr/local/cuda/lib64",
                    *commands]
    if not measure:
        subprocess.run(args, env=env, check=True)
        return
    readings = []
    with subprocess.Popen(args, env=env, start_new_session=True) as process:
        while process.poll() is None:
            lines = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_gpu_memory",
                "--format=csv,noheader,nounits", "-i", uuid], text=True)
            used = 0
            for line in lines.splitlines():
                device, pid, mib = [field.strip() for field in line.split(",")]
                try:
                    if device == uuid and os.getpgid(int(pid)) == process.pid:
                        used += int(mib)
                except ProcessLookupError:
                    continue
            if used:
                readings.append(used)
            time.sleep(0.4)
        if process.returncode:
            raise subprocess.CalledProcessError(process.returncode, args)
    return dict(sampled_peak_process_MiB=max(readings, default=None), nonzero_samples=len(readings))

if measure_only:
    measure_dir = Path(tempfile.mkdtemp(prefix="timing-", dir=run))
    train = measure_dir/"train"
    train.mkdir()
    diag = {"category":"webbing", "gpu_uuid":uuid, "gpu":gpu}
    diag["train"] = guest(["python3", "src/platform_entry.py", "train", "--device", "cuda"], train, measure=True)
    reference = read(inp/"pred/pred.json")
    for warmups in (0, 3):
        dest = measure_dir/str(warmups)
        dest.mkdir()
        sample = guest(["python3", "src/predict.py", "--device", "cuda", "--model", "/input/model/output.bin",
                        "--images", "/input/imgs", "--out", "/output/pred", "--warmup", str(warmups)], dest, measure=True)
        predictions = read(dest/"pred/pred.json")
        assert predictions == reference
        for rec in reference.values():
            rel = rec["anomaly_map"]
            assert np.array_equal(np.load(dest/"pred"/rel), np.load(inp/"pred"/rel))
        sample["inference"] = read(dest/"pred/inference.json")
        assert sample["inference"]["state_unchanged"]
        diag[str(warmups)] = sample
    (d/"runtime-measurement.json").write_text(json.dumps(diag, indent=2))
    sys.exit(0)

if not evaluate_only:
    guest(["python3","-c","import torch, pathlib, json; x=torch.ones(1,device='cuda'); pathlib.Path('/output/gpu.json').write_text(json.dumps(dict(torch=torch.__version__,cuda=torch.version.cuda,device=torch.cuda.get_device_name(),value=x.item())))"], probe)
    guest(["python3", "src/platform_entry.py", "train", "--device", "cuda"], train_out)
    os.link(train_out/"output.bin", inp/"model/output.bin")
    guest(["sh", "start.sh", "/input", "/output"], display, "/home/apps/ats-reasoning-tool")
    pred = inp/"pred"
    ref = prior/"input/pred"
    new, old = read(pred/"pred.json"), read(ref/"pred.json")
    assert len(new) == 3 and new.keys() == old.keys()
    comp = []
    for key in sorted(new):
        a = np.load(pred/new[key]["anomaly_map"], allow_pickle=False)
        b = np.load(ref/old[key]["anomaly_map"], allow_pickle=False)
        assert a.shape == b.shape and np.isfinite(a).all()
        polygon = Path(key).stem+".json"
        comp.append(dict(image=key, score=float(new[key]["anomaly_score"]), reference_score=float(old[key]["anomaly_score"]),
                         max_map_delta=float(np.max(np.abs(a.astype(float)-b))),
                         polygons_equal=read(display/polygon) == read(prior/"output"/polygon)))
    log = (display/"reasoning.log").read_text().splitlines()
    assert log[-1] == "reasoning close success" and sum("algRunTime=" in line for line in log) == 3
    assert read(pred/"inference.json")["state_unchanged"]
    assert "finish" in (train_out/"state.txt").read_text().splitlines()[-1]
    count = len(list((inp/"original/input_data/images/train").rglob("*.png")))
    assert count == 19
    weights = root/"opt/qzb/pretrained/resnet18-f37072fd.pth"
    assert hashlib.sha256(weights.read_bytes()).hexdigest() == "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"
    performance = read(pred/"inference.json")
    training = read(train_out/"training.json")
    summary = dict(category="webbing", image_root="fresh umoci unpack", runtime="PRoot + host GPU driver",
                   daemon_tested=False, train_images=count, test_images=len(new), device=read(probe/"gpu.json"),
                   training_peak_allocated_MiB=training["cuda_peak_allocated_mb"],
                   inference_images=performance["images"], warmup_iterations=performance["warmup_iterations"],
                   state_unchanged=True, training_and_prediction_logs_valid=True, samples=comp,
                   run=run.name)
    (d/"gpu-verification.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary), flush=True)

pred = inp/"pred"
new = read(pred/"pred.json")
# Recover labels only after inference has exited, in a separate evaluation mount.
dataset = d.parents[1]/"stage4/full30_v1/Omni-AD-30-release"
case = dataset/"webbing"
ev = Path(tempfile.mkdtemp(prefix="evaluation-", dir=run))
evpred = ev/"pred"
evpred.mkdir(parents=True)
named = {}
for source in (case/"test").rglob("*.png"):
    opaque = hashlib.sha256(source.relative_to(dataset).as_posix().encode()).hexdigest()[:20]
    key = "test/" + opaque + ".png"
    if key not in new:
        continue
    rel = source.relative_to(case)
    target = ev/"data"/rel
    target.parent.mkdir(parents=True, exist_ok=True)
    os.link(source, target)
    if rel.parts[1] != "good":
        mask = Path("ground_truth")/rel.parts[1]/(source.stem+"_mask.png")
        (ev/"data"/mask).parent.mkdir(parents=True, exist_ok=True)
        original_mask = case/"ground_truth"/rel.parts[1]/source.name
        os.link(original_mask if original_mask.is_file() else case/mask, ev/"data"/mask)
    amap = new[key]["anomaly_map"]
    (evpred/amap).parent.mkdir(parents=True, exist_ok=True)
    os.link(pred/amap, evpred/amap)
    named[rel.as_posix()] = new[key]
assert len(named) == len(new)
(evpred/"pred.json").write_text(json.dumps(named))
guest(["python3", "/opt/qzb/official_eval/eval_offline.py", "--pred-path", "/output/pred",
       "--data-path", "/output/data", "--device", "cuda", "--out", "/output/metrics.json"], ev)
metrics = read(ev/"metrics.json")
assert metrics["meta"]["n_matched"] == 3 and len(metrics["result"]) == 7
assert all(np.isfinite(value) for value in metrics["result"].values())
(d/"official-metrics-smoke.json").write_text(json.dumps(metrics, indent=2))
