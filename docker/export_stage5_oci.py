"""Export and validate the stage-five Docker load archive without a daemon."""
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile
import zipfile

d = Path.cwd()
image = str(d / "oci") + ":stage5"
um = str(d / "tools/root/usr/bin/umoci")
sk = str(d / "tools/root/usr/bin/skopeo")

def run(*args):
    print(*args, flush=True)
    subprocess.run(args, check=True)

def sha(stream):
    return hashlib.file_digest(stream, "sha256").hexdigest()

if not (d / "repacked.ok").exists():
    run(um, "repack", "--image", image, str(d / "bundle"))
    run(um, "config", "--image", image, "--clear=config.cmd", "--config.workingdir=/opt/qzb",
        "--config.cmd=python3", "--config.cmd=src/platform_entry.py", "--config.cmd=predict",
        "--config.env=PYTHONDONTWRITEBYTECODE=1", "--config.env=PYTHONUNBUFFERED=1",
        "--config.env=DEBIAN_FRONTEND=noninteractive", "--config.env=OMP_NUM_THREADS=2",
        "--config.env=MKL_NUM_THREADS=2")
    (d / "repacked.ok").touch()
archive = d / "qizhi-task1-stage5.tar"
out = archive.with_suffix(".zip")
if not archive.exists():
    tmp = d / "export.partial.tar"
    tmp.unlink(missing_ok=True)
    run(sk, "--policy", str(d / "policy.json"), "copy", "oci:" + image,
        "docker-archive:" + str(tmp) + ":qizhi-task1:stage5")
    tmp.replace(archive)
reference = json.loads(subprocess.check_output([sk, "inspect", "--config", "oci:" + image]))
assert reference["config"]["Cmd"] == ["python3", "src/platform_entry.py", "predict"]
assert reference["config"]["WorkingDir"] == "/opt/qzb"
assert reference["os"] == "linux" and reference["architecture"] == "amd64"
if not out.exists():
    tmp = out.with_suffix(".partial.zip")
    print("Compressing Docker archive", flush=True)
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        z.write(archive, archive.name)
    tmp.replace(out)
print("Reading ZIP and checking every Docker layer", flush=True)
hashes, small = {}, {}
with zipfile.ZipFile(out) as z:
    assert z.namelist() == [archive.name]
    with z.open(archive.name) as raw:
        with tarfile.open(fileobj=raw, mode="r|") as tar:
            for entry in tar:
                if entry.isfile():
                    stream = tar.extractfile(entry)
                    if entry.size < 2_000_000 and not entry.name.endswith("/layer.tar"):
                        small[entry.name] = stream.read()
                    else:
                        hashes[entry.name] = sha(stream)
        while raw.read(1 << 20):
            pass
manifest, = json.loads(small["manifest.json"])
tag, = manifest["RepoTags"]
assert tag.removeprefix("docker.io/library/") == "qizhi-task1:stage5"
cfg = json.loads(small[manifest["Config"]])
config_digest = hashlib.sha256(small[manifest["Config"]]).hexdigest()
assert config_digest + ".json" == manifest["Config"]
index = json.loads((d/"oci/index.json").read_text())
descriptor, = [entry for entry in index["manifests"] if entry["annotations"]["org.opencontainers.image.ref.name"] == "stage5"]
oci_manifest = json.loads((d/"oci/blobs/sha256"/descriptor["digest"].removeprefix("sha256:")).read_text())
assert oci_manifest["config"]["digest"] == "sha256:" + config_digest
assert cfg["config"] == reference["config"] and cfg["rootfs"] == reference["rootfs"]
def digest_layer(name):
    if name in hashes:
        return hashes[name]
    return hashlib.sha256(small[name]).hexdigest()
assert ["sha256:" + digest_layer(n) for n in manifest["Layers"]] == cfg["rootfs"]["diff_ids"]
with out.open("rb") as f:
    digest = sha(f)
size = out.stat().st_size
summary = dict(zip_name=out.name, zip_bytes=size, under_5_decimal_GB=size <= 5_000_000_000,
               zip_sha256=digest, docker_tag=manifest["RepoTags"][0], docker_layers=len(manifest["Layers"]),
               all_layer_diff_ids_verified=True, config_verified=True, zip_crc_verified=True,
               base=json.loads((d/"base.json").read_text()))
(d/"archive-verification.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary), flush=True)
