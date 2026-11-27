"""Profile previously slow and control images from the full layer2-256 GPU run."""

import argparse
import json
from pathlib import Path

import numpy as np
import cv2
from PIL import Image
import torch

from baseline import load_model
from omni_ad import load_rgb
from profile_inference import gpu_status, measure, verify


def read_rgb_without_copy(path):
    with path.open("rb") as stream:
        image = Image.open(stream)
        if image.mode != "RGB":
            return image.convert("RGB")
        image.load()
        return image


def read_opencv_rgb(path):
    bgr = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8),
                       cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def select(run):
    groups, counts = {}, {}
    for file in sorted(run.glob("*/pred/inference.json")):
        category = file.parent.parent.name
        record = json.loads(file.read_text())
        if not record["state_unchanged"] or record["device"] != "cuda":
            raise ValueError(f"Invalid reference run for {category}")
        group = sorted(record["images"], key=lambda r: (r["milliseconds"], r["image"]))
        groups[category] = group
        counts[category] = sum(r["milliseconds"] > 100 for r in group)
    slow = sorted(groups, key=lambda c: -counts[c])[:3]
    control = max((c for c in groups if counts[c] == 0), key=lambda c: len(groups[c]))
    products = {}
    for c in [*slow, control]:
        g = groups[c]
        indices = [0, len(g)//2, len(g)-2, len(g)-1]
        if len(set(indices)) != 4:
            raise ValueError(f"Insufficient distinct test samples for {c}")
        products[c] = [g[i] for i in indices]
    return products, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=8)
    parser.add_argument("--decoder-pair", action="store_true", help="Compare file-to-output Pillow and OpenCV times")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    args.out.mkdir(parents=True, exist_ok=False)
    selected, counts = select(args.run)
    torch.set_num_threads(2)
    results = {"gpu": torch.cuda.get_device_name(), "repeats": args.repeats, "historical_over_100": counts,
               "selection": selected, "products": {}}
    for category, group in selected.items():
        case = args.run / category
        pred = case / "pred"
        inference = json.loads((pred / "inference.json").read_text())
        reference = json.loads((pred / "pred.json").read_text())
        model = load_model(case / "model/output.bin", "cuda")
        if model.image_size != 256 or model.feature_mode != "layer2":
            raise ValueError(f"Unexpected checkpoint for {category}")
        state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        threshold = inference["visualization_threshold"]
        paths = [case/"inputs"/r["image"] for r in group]
        images = {p:load_rgb(p) for p in paths}
        readers = {"file":load_rgb, "segments":load_rgb, "rgb":images.__getitem__, "avoid_copy":read_rgb_without_copy}
        if args.decoder_pair:
            readers = {"file": load_rgb, "opencv": read_opencv_rgb}
        for p in paths:
            for reader in readers.values():
                np.testing.assert_array_equal(np.asarray(images[p]), np.asarray(reader(p)))
            measure(model, p, False, threshold)
        samples, loads = [], []
        for epoch in range(args.repeats):
            loads.append(gpu_status())
            for index in range(len(paths)):
                p = paths[(epoch+index) % len(paths)]
                modes = list(readers)
                offset = (epoch+index) % len(modes)
                for mode in modes[offset:] + modes[:offset]:
                    row, output = measure(model, p, mode == "segments", threshold, read_image=readers[mode])
                    row.update(mode=mode, repeat=epoch+1)
                    samples.append(row)
                    if epoch == 0:
                        verify(pred, reference, p, output)
                    del output
        if not all(torch.equal(v.cpu(), state[k]) for k,v in model.state_dict().items()):
            raise RuntimeError(f"Inference changed the model for {category}")
        results["products"][category] = {"samples":samples,"gpu_status":loads,"state_unchanged":True}
        print(f"Measured {category}: {len(samples)} timings", flush=True)
        (args.out/"timings.json").write_text(json.dumps(results,indent=2))


if __name__ == "__main__":
    main()
