"""Split cached PNG reading, decoding and prediction-file writing for selected samples."""

import argparse
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import numpy as np
from PIL import Image


def pillow_rgb(data):
    with Image.open(BytesIO(data)) as source:
        return np.asarray(source.convert("RGB"))


def opencv_rgb(data):
    bgr = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("run", "timings", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    timings = json.loads(args.timings.read_text())
    result = {}
    with TemporaryDirectory(dir=args.out.parent) as temp:
        for cat, group in timings["selection"].items():
            pred = args.run / cat / "pred"
            predictions = json.loads((pred / "pred.json").read_text())
            rows = []
            for case in group:
                name = case["image"]
                path = args.run / cat / "inputs" / name
                data = path.read_bytes()
                equivalent = np.array_equal(pillow_rgb(data), opencv_rgb(data))
                record = predictions["test/" + name]
                amap = np.load(pred / record["anomaly_map"], allow_pickle=False)
                polygons = json.loads((pred / "display" / (path.stem + ".json")).read_text())
                for i in range(6):
                    start = perf_counter()
                    data = path.read_bytes()
                    row = {"image":name, "repeat":i+1, "cached_read_ms":(perf_counter()-start)*1000,
                           "opencv_same_rgb":bool(equivalent)}
                    methods = [("pillow_ms",pillow_rgb), ("opencv_ms",opencv_rgb)]
                    for key, decoder in (methods if i%2==0 else reversed(methods)):
                        start = perf_counter()
                        decoded = decoder(data)
                        row[key] = (perf_counter()-start)*1000
                        del decoded
                    if i == 0:
                        start = perf_counter()
                        np.save(Path(temp) / (path.stem + ".npy"), amap, allow_pickle=False)
                        (Path(temp) / (path.stem + ".json")).write_text(json.dumps(polygons))
                        row["write_ms"] = (perf_counter()-start)*1000
                    rows.append(row)
            result[cat] = rows
    args.out.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
