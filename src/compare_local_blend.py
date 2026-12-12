"""Evaluate prespecified equal-weight heatmap blends on the fixed local holdout."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import sys

import cv2
import numpy as np
from PIL import Image
import torch

from compare_dino_patchcore import SPLIT_HASH
from compare_patchcore import read
from dino_local_study import LocalModel, digest, pixel_pr
from dino_patch_encoder import DINO_HASH, PatchEncoder
from evaluate_tiled_full_development import write
from omni_ad import load_rgb


NAMES = {"old": "上版", "selected": "开发集选定模型", "mix_selected": "上版与选定模型五五平均",
         "pair": "试验类固定 336 两层", "mix_pair": "上版与固定 336 两层五五平均"}


def combine(a, b):
    if a.shape != b.shape or a.dtype != np.float32 or b.dtype != np.float32:
        raise ValueError("Expected paired original-size float32 maps")
    return (a + b) * np.float32(.5)


def metric_table(average):
    return ["| 方法 | 29 类像素 AP | 29 类像素 F1 |", "| --- | ---: | ---: |", *[
        f"| {label} | {average[k]['pixel_ap']:.2%} | {average[k]['pixel_f1']:.2%} |" for k, label in NAMES.items()]]


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/stage6"))
    p.add_argument("--data", type=Path, default=Path("../Omni-AD-30-release"))
    p.add_argument("--split", type=Path, default=Path("../项目记录/第二阶段/验证划分.json"))
    p.add_argument("--weights", type=Path, default=Path("../pretrained/dinov2_vits14_pretrain.pth"))
    p.add_argument("--official", type=Path, default=Path("../赛事资料/官方离线评测脚本"))
    p.add_argument("--out", type=Path, default=Path("runs/stage6/local_blend_v1"))
    args = p.parse_args()
    sys.path.insert(0, str(args.official.resolve()))
    import eval_offline as ev
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    old_dir = args.root / "unified_dino_expanded_r3"
    new_dir = args.root / "unified_layers_v1"
    banks = args.root / "dino_layers_v1"
    old, new, frozen, controls = [read(path) for path in (old_dir / "summary.json", new_dir / "summary.json",
                      banks / "frozen.json", args.root / "dino_layers_controls/summary.json")]
    if (digest(args.split) != SPLIT_HASH or digest(args.weights) != DINO_HASH or
            any(v["split_sha256"] != SPLIT_HASH for v in (old, new, frozen)) or
            digest(banks/"frozen.json") != new["selection_sha256"] or new["selection_sha256"] != controls["selection_sha256"]):
        raise ValueError("Unexpected split, weights or frozen controls")
    groups = defaultdict(list)
    for row in read(args.split)["holdout"]:
        groups[row["category"]].append({**row, "id": sha256(row["image"].encode()).hexdigest()[:20]})
    if (groups.keys() != old["categories"].keys() or groups.keys() != new["categories"].keys() or
            len(groups) != 29 or sum(map(len, groups.values())) != 448):
        raise ValueError("Incomplete holdout")
    enc = PatchEncoder("dinov2_small", long_edge=336).eval().requires_grad_(False)
    state = torch.load(args.weights, map_location="cpu", weights_only=True)
    enc.load_state_dict({k: state[k] for k in enc.state_dict()})
    del state
    model = LocalModel(enc, "pair")
    args.out.mkdir(parents=True, exist_ok=False)
    config = dict(weight_old=.5, weight_partner=.5, split_sha256=SPLIT_HASH, weights=DINO_HASH,
                  source_sha256=digest(Path(__file__)), previous_sha256=digest(old_dir/"summary.json"),
                  selected_sha256=digest(new_dir/"summary.json"), selection_sha256=new["selection_sha256"])
    write(args.out/"config.json", config)
    results, max_control_delta = {}, 0.
    for n, (name, rows) in enumerate(groups.items(), 1):
        trial = frozen["categories"].get(name)
        changed = new["categories"][name]["mode"] != "previous"
        model_is_pair = new["categories"][name]["mode"] == "336_pair"
        if trial and not model_is_pair:
            bank_path = banks / f"{name}_336_pair.pt"
            if digest(bank_path) != trial["banks"]["336_pair"]:
                raise ValueError("Changed normal bank")
            bank = torch.load(bank_path, map_location="cpu", weights_only=True)
            model.bank.copy_(bank["bank"])
            model.normal_scale.copy_(bank["scale"])
        dirs = [d/name/"input/pred" for d in (old_dir, new_dir)]
        indexes = [read(d/"pred.json") for d in dirs]
        ids = {"test/"+r["id"]+".png" for r in rows}
        if any(set(idx) != ids for idx in indexes) or any(read(d.parent.parent/"selection.json") != rows for d in dirs):
            raise ValueError("Unpaired holdout images")
        masks, maps = [], {"old": []}
        if changed:
            maps.update(selected=[], mix_selected=[])
        if trial and not model_is_pair:
            maps.update(pair=[], mix_pair=[])
        for r in rows:
            key = "test/"+r["id"]+".png"
            l, h = [idx[key] for idx in indexes]
            if l["anomaly_score"] != h["anomaly_score"]:
                raise ValueError("Image score changed")
            a, b = [np.load(d / obj["anomaly_map"], mmap_mode="r", allow_pickle=False) for d,obj in zip(dirs,(l,h))]
            with Image.open(args.data/r["image"]) as img:
                shape = img.height, img.width
            size = ev.target_size(*shape, 512)
            if a.shape != shape or b.shape != shape or (not changed and not np.array_equal(a,b)):
                raise ValueError("Invalid heatmaps")
            raw = {"old": a}
            if changed:
                raw.update(selected=b, mix_selected=combine(a,b))
            if trial and not model_is_pair:
                _, pair = model.predict(load_rgb(args.data/r["image"]))
                raw.update(pair=pair, mix_pair=combine(a,pair))
            for method, heat in raw.items():
                if (not np.isfinite(heat).all() or heat.min()<0 or heat.max()>1):
                    raise ValueError("Invalid score")
                maps[method].append(ev._resize_amap(heat, *size) if size != shape else heat.astype(np.float64))
            if r["label"]:
                mask = ev.load_gt_mask(str(args.data/r["mask"]))
                if mask.shape != shape:
                    raise ValueError("Misaligned mask")
                masks.append((ev._resize_mask(mask,*size) if size!=shape else mask).astype(bool))
            else:
                masks.append(np.zeros(size, dtype=bool))
        scores = {method: pixel_pr(masks, values) for method, values in maps.items()}
        for method in ("selected","mix_selected"):
            scores.setdefault(method,scores["old"])
        scores.setdefault("pair", scores["selected"] if model_is_pair else scores["old"])
        scores.setdefault("mix_pair", scores["mix_selected"] if model_is_pair else scores["old"])
        for method, ref in (("old", old["categories"][name]["metrics"]), ("selected",new["categories"][name]["metrics"]),
                            ("pair",controls["categories"][name]["336_pair"] if trial else scores["old"])):
            delta = max(abs(ref[k]-scores[method][k]) for k in scores[method])
            max_control_delta=max(max_control_delta,delta)
            if delta>1e-4:
                raise ValueError(f"{name} {method} control drifted by {delta}")
        results[name] = dict(images=len(rows),scores=scores)
        write(args.out/(name+".json"),results[name])
        print(n, name, {k:round(100*scores[k]["pixel_ap"],3) for k in NAMES}, flush=True)
    avg = {m:{k:mean(r["scores"][m][k] for r in results.values()) for k in ("pixel_ap","pixel_f1")} for m in NAMES}
    summary = dict(config=config,categories=results, macro=avg, images=sum(map(len,groups.values())),
                   max_control_delta=max_control_delta, unchanged_image_scores=448)
    write(args.out/"summary.json",summary)
    docs=Path("reports/dino-local-study")
    docs.mkdir(exist_ok=True,parents=True)
    write(docs/"blend.json",summary)
    lines=["# 固定权重热图融合", "", "同一批 29 类、448 张保留图，按类别等权平均。"
           "在原图尺寸将两张异常热图各取 50%，再用官方口径将掩码和热图对齐到长边 512。没有按类别调整权重。"
           "模型只输出已有的整图分数。两组融合均为本机离线评测，尚未进行统一入口部署或测速。", "",
           *metric_table(avg), "", "固定 336 两层仅作用于本轮 14 个试验类别，其他 15 类保持原模型。"
           "保留集已多次用于实验；本轮没有引入新的盲测数据。", "",
           "| 类别 | 图数 | 上版 AP | 选定模型 AP | 上版＋选定 AP | 固定 336 AP | 上版＋336 AP |",
           "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name,r in results.items():
        lines.append("| "+" | ".join([name,str(r["images"])]+[f"{r['scores'][k]['pixel_ap']:.2%}" for k in NAMES])+" |")
    lines += ["","[逐类数据与输入校验值](blend.json) · [上一轮统一推理对照](README.md)",
              "", "本机复跑使用 `python src/compare_local_blend.py --out runs/stage6/local_blend_repeat`。",""]
    (docs/"blend.md").write_text("\n".join(lines),encoding="utf-8")
    print(json.dumps(avg),flush=True)


if __name__ == "__main__":
    main()
