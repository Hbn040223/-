"""Compare the fixed five-class DINO pilot against frozen team and local references."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import subprocess


TEAM = "f63d297e6466091901e762b2ef24eaa448b8919e:experiments/vit_ad/"
LABELS = {"spindle_top": "主轴顶部", "iron_lattice": "铁网", "infusion_bottle_bottom5": "输液瓶底",
          "capacitor1": "电容", "ceramic_wafer": "陶瓷片"}
METRICS = ("pixel_ap", "pixel_f1")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def team(name):
    return subprocess.check_output(["git", "show", TEAM + name])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    split = read("../项目记录/第二阶段/验证划分.json")
    teammate = json.loads(team("results/dinov2_summary.json"))
    manifest = team("development.json")
    if (sha256(manifest).hexdigest() != teammate["manifest_sha256"]
            or sorted(r["image"] for r in split["development"]) != sorted(json.loads(manifest))):
        raise ValueError("Different development manifest")
    baseline = read("../项目记录/第五阶段/30类裁图定位对照.json")["categories"]
    ceramic = read("../项目记录/第六阶段/陶瓷片局部对比度结果.json")
    frozen = read("reports/patchcore-localization/holdout-29.json")["categories"]
    tables = {}
    provenance = {}
    for stage in ("development", "holdout"):
        rows = {}
        for cat in LABELS:
            history = (ceramic["development"]["dark"] if cat == "ceramic_wafer" else
                       baseline[cat]["baseline" if cat == "capacitor1" else "tiled_patchcore"])
            current = history if stage == "development" else frozen[cat]["metrics"]
            rows[cat] = entry = {"current": {k: current[k] for k in METRICS}}
            if stage == "development":
                entry["team_shared"] = {k: teammate["per_category"][cat][k] for k in METRICS}
                entry["resnet_tiles_plain"] = {k: baseline[cat]["tiled_patchcore"][k] for k in METRICS}
            expected = [r for r in split[stage] if r["category"] == cat]
            for mode in ("full", "tiles"):
                run = read(args.run / f"{cat}_{mode}.{stage}.json")
                if (run["images"] != len(expected) or run["train"] != baseline[cat]["train_images"]
                        or run["stage"] != stage or run["category"] != cat or run["mode"] != mode):
                    raise ValueError("Unpaired evaluation")
                key = cat + "_" + mode
                if key in provenance and provenance[key] != run["bank_sha256"]:
                    raise ValueError("Development and holdout used different banks")
                provenance[key] = run["bank_sha256"]
                entry["dino_" + mode] = run["results"]["plain"]
                entry["dino_" + mode + "_with_ceramic_cue"] = run["results"].get("dark", run["results"]["plain"])
            entry["images"] = len(expected)
            entry["anomalous_images"] = sum(r["label"] for r in expected)
        macro = {method: {k: mean(r[method][k] for r in rows.values()) for k in METRICS}
                 for method in next(iter(rows.values())) if isinstance(next(iter(rows.values()))[method], dict)}
        tables[stage] = dict(per_category=rows, macro=macro, images=sum(r["images"] for r in rows.values()))
    args.out.mkdir(exist_ok=True, parents=True)
    values = tables["holdout"]["per_category"]
    recomposed = {key: mean(values[c]["dino_tiles_with_ceramic_cue"][key] if c in values
                            else v["metrics"][key] for c, v in frozen.items()) for key in METRICS}
    (args.out / "results.json").write_text(json.dumps(dict(config=run["config"], banks=provenance,
                                                           recomposed_29_holdout=recomposed, **tables),
                                                      indent=2) + "\n", encoding="utf-8")
    lines = ["# 本机 DINOv2 + PatchCore 裁图实验", "",
             "固定五类。开发集 280 张，保留集 74 张。下表为像素 AP，按类别等权平均。两组 DINOv2 都是本次实测；队友共享模型和当前方案取自相同清单的历史记录。",
             "", "DINOv2 ViT-S/14 使用第 6、12 层 patch token。每类仅用正常训练图建立最多 2048 条不同特征的近邻库。全图和裁图组各自建库，各自的输入长边均为 256。裁图组使用 4 个覆盖原宽高各 60% 的重叠窗口，线性融合重叠热图。评测沿用官方长边 512、像素 PR 曲线和最大 F1。",
             "", "当前方案在主轴顶部、铁网和瓶底用 ResNet-18 裁图；电容用全图统计；陶瓷片额外使用定向补库及局部亮度对比。新模型的亮度对比沿用原先正常陶瓷图校准的尺度，未用开发或保留标注重新校准。", ""]
    for stage, heading in (("development", "开发集"), ("holdout", "保留集")):
        tab = tables[stage]
        methods = ["current"] + (["team_shared", "resnet_tiles_plain"] if stage == "development" else []) + [
            "dino_full", "dino_tiles", "dino_full_with_ceramic_cue", "dino_tiles_with_ceramic_cue"]
        header = ["类别", "图数", "当前方案"] + (["队友共享 DINO", "ResNet 单纯裁图"] if stage == "development" else []) + [
            "DINO 全图近邻", "DINO 裁图近邻", "DINO 全图＋陶瓷增强", "DINO 裁图＋陶瓷增强"]
        lines += ["## " + heading, "", "| " + " | ".join(header) + " |", "| " + " | ".join(["---"]*len(header))+" |"]
        for cat, row in list(tab["per_category"].items()) + [("五类平均 AP", tab["macro"]), ("五类平均 F1", tab["macro"])]:
            metric = "pixel_f1" if cat.endswith("F1") else "pixel_ap"
            cells = [LABELS.get(cat, cat), str(row.get("images", tab["images"]))] + [f"{100*row[m][metric]:.2f}%" for m in methods]
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
    lines += [f"若其余 24 类沿用原模型，按类别替换本轮五类像素结果，29 类保留集的像素 AP 汇总为 {100*recomposed['pixel_ap']:.2f}%，像素 F1 为 {100*recomposed['pixel_f1']:.2f}%。这是历史结果与本轮结果的合算值。后续验证见 [29 类统一入口实测](unified-29.md)。", "",
              "这是五类定位试验。没有改变统一推理入口或整图打分，未做 30 类整体验收、平台打分或测速。保留集此前已在其他实验中使用，主轴顶部的保留集仅 4 张。", "",
              "[各类 AP、F1、权重与特征库校验值](results.json)", "",
              "```powershell", "python src/compare_dino_patchcore.py --out runs/stage6/dino_pilot_v1",
              "python src/compare_dino_patchcore.py --out runs/stage6/dino_pilot_v1 --holdout",
              "python src/summarize_dino_pilot.py --run runs/stage6/dino_pilot_v1 --out reports/dino-patchcore-pilot", "```", ""]
    (args.out / "README.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({k: v["macro"] for k, v in tables.items()}, indent=2))


if __name__ == "__main__":
    main()
