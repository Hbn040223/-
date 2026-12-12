"""Regenerate the audit and the paired metrics from the stable60_v1 server archive."""
from collections import Counter
from hashlib import sha256
import csv
import json
from pathlib import Path
import tarfile
from statistics import mean

from robust_choice import select,expand,subsets
from stable_maps import OPTIONS
from repeat_gate import choose

ROOT=Path(__file__).resolve().parents[2]
RUN=ROOT/"runs/stage6/wht_stable60_v1"
OUT=ROOT/"reports/wht-stable-60"
OLD=ROOT/"reports/wht-tiles-55/summary.json"
SIL="silicon_piece1"
NAMES=("previous","core","stable")
LABELS={"pixel_ap":"像素 AP","pixel_f1":"像素 F1","pixel_aupro":"像素 AUPRO",
        "image_ap":"整图 AP","image_f1":"整图 F1","weighted":"五项加权"}
def digest(b):
    return sha256(b).hexdigest()


def read_bundle():
    old=json.loads(OLD.read_bytes())
    split=(ROOT.parent/"项目记录/第二阶段/验证划分.json").read_bytes()
    first=set(json.loads((RUN.parent/"wht_tiles_55_v1/dev536.json").read_bytes()))
    with tarfile.open(RUN/"stable.tar.gz") as f:
        def blob(k):
            return f.extractfile(k+".json").read()
        def load(k):
            return json.loads(blob(k))
        summary=load("summary")
        plan=load("frozen")
        conf=summary["config"]
        assert conf==plan["config"] and summary["selection"]==digest(blob("frozen"))
        assert conf["previous"]==old["selection_sha256"]
        assert conf["split"]==digest(split)
        for name,h in conf["code"].items():
            assert h==digest(Path(__file__).with_name(name).read_bytes().replace(b"\r\n",b"\n"))
        split=json.loads(split)
        recipes=plan["policies"]
        assert recipes["previous"]==old["selected_recipe"]
        cats=sorted(plan["dev_records"])
        assert len(cats)==29 and set(cats)==set(summary["per_class"])
        dev,held={},{}
        for c in cats:
            k="development/"+c
            assert digest(blob(k))==plan["dev_records"][c]
            d=dev[c]=load(k)
            h=held[c]=load("holdout/"+c)
            assert d["config"]==h["config"]==conf
            assert d["selection"] is None and h["selection"]==summary["selection"]
            rows=expand([q for q in split["development"] if q["category"]==c],first)
            assert [q["image"] for q in rows]==d["paths"] and d["subsets"]==subsets(rows,first)
            assert h["paths"]==[q["image"] for q in split["holdout"] if q["category"]==c]
            decision=select(d["metrics"],sum(q["label"] for q in rows),OPTIONS)
            assert decision==d["decision"]
            for name in ("core","stable"):
                assert recipes[name][c]==decision[name]==d["repeat"]["full"][name]
            for name in NAMES:
                assert [r[name] for r in h["choices"]]==[recipes[name].get(g,"baseline") for g in h["groups"]]
                assert h["metrics"][name]==summary["per_class"][c][name]
        dev_paths=[x for d in dev.values() for x in d["paths"]]
        held_paths=[x for h in held.values() for x in h["paths"]]
        assert len(set(dev_paths))==998==len(dev_paths) and first<=set(dev_paths)
        assert len(set(held_paths))==448==len(held_paths) and not set(held_paths).intersection(dev_paths)
        for name in NAMES:
            values=summary["macro"][name]
            for k,v in values.items():
                if k=="weighted":
                    w=(13*(values["pixel_ap"]+values["pixel_f1"])+6*values["pixel_aupro"]
                       +9*(values["image_ap"]+values["image_f1"]))/50
                else:
                    w=mean(h["metrics"][name][k] for h in held.values())
                assert abs(v-w)<1e-12
        ref=old["holdout"]["per_class"]
        err=max(abs(ref[c]["selected"][k]-v) for c,h in held.items() for k,v in h["metrics"]["previous"].items())
        assert abs(err-summary["max_replay_error"])<1e-12
        with tarfile.open(RUN.parent/"wht_tiles_55_v1/archive.tar.gz") as prior:
            assert digest(prior.extractfile("trial/selection.json").read())==conf["previous"]
            errors=[]
            for c,h in held.items():
                record=json.loads(prior.extractfile("trial/holdout/"+c+".json").read())
                assert record["paths"]==h["paths"]
                errors.extend(abs(a-b) for a,b in zip(h["scores"],record["scores"],strict=True))
            assert len(errors)==448 and max(errors)==summary["max_score_error"]
        assert err<1e-5 and summary["max_score_error"]<1e-6
        # The gate can reuse entire category results ONLY for uniform, correct routing.
        assert summary["route_matches"]==448 and old["holdout"]["retrieved_same_group"]==448
        gate_plan=load("gate_plan")
        assert gate_plan["script"]==digest(Path(__file__).with_name("repeat_gate.py").read_bytes().replace(b"\r\n",b"\n"))
        assert f.getmember("gate_plan.json").mtime<=f.getmember("frozen.json").mtime
        methods={c:choose(dev[c]["repeat"]) for c in cats}
        items={c:ref[c]["baseline"] if k=="wcoat" else held[c]["metrics"][k] for c,k in methods.items()}
        avg={k:mean(x[k] for x in items.values()) for k in LABELS if k!="weighted"}
        avg["weighted"]=(13*(avg["pixel_ap"]+avg["pixel_f1"])+6*avg["pixel_aupro"]
                         +9*(avg["image_ap"]+avg["image_f1"]))/50
        gate=dict(commit=gate_plan,sources=methods,macro=avg,per_class=items,
                  recipe={c:"baseline" if k=="wcoat" else recipes[k][c] for c,k in methods.items()})
        OUT.mkdir(exist_ok=True,parents=True)
        (OUT/"recipe.json").write_bytes(json.dumps(gate["recipe"],sort_keys=True,indent=2).encode())
        (OUT/"gate.json").write_text(json.dumps(gate,indent=2),encoding="utf8")
        for k in ("summary","frozen"):
            (OUT/(k+".json")).write_bytes(blob(k))
    return summary,plan,dev,held,old,gate


def report(s,plan,d,h,old,gate):
    def ap(c,k):
        if k=="gate":
            return 100*gate["per_class"][c]["pixel_ap"]
        return 100*h[c]["metrics"][k]["pixel_ap"]
    def delta(c):
        return ap(c,"stable")-ap(c,"previous")
    def agreement(c,k):
        rep=d[c]["repeat"]
        return 100*rep["matches"][k]/len(rep["replicates"])
    def winner(c):
        return plan["policies"]["stable"][c]
    def stress(c,k):
        return min(100*(x["ap"]-d[c]["metrics"]["baseline"][j]["ap"])
                   for j,x in d[c]["metrics"][k].items() if j!="all")
    def wc(c):
        return 100*old["holdout"]["per_class"][c]["baseline"]["pixel_ap"]
    def dev_ap(c,k):
        return 100*d[c]["metrics"][k]["all"]["ap"]
    cats=sorted(d,key=delta)
    small=[c for c in cats if len(d[c]["paths"])<20]
    low=[c for c in cats if len(h[c]["paths"])<10]
    r=plan["policies"]
    diag={c:{k:d[c][k] for k in ("decision","repeat","metrics")} for c in cats}
    (OUT/"development.json").write_text(json.dumps(diag,ensure_ascii=False,allow_nan=False,indent=2),encoding="utf8")
    with (OUT/"per_category.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f)
        w.writerow(["category","dev_n","holdout_n","previous_choice","core_choice","stable_choice",
                    "dev_previous_ap_pct","dev_stable_ap_pct","worst_stable_vs_wcoat_pp","resample_type",
                    "best_ap_agreement_pct","core_agreement_pct","stable_agreement_pct","wcoat_ap_pct",
                    "previous_ap_pct","core_ap_pct","stable_ap_pct","stable_minus_previous_pp",
                    "gate_source","gate_choice","gate_ap_pct","gate_minus_previous_pp"])
        for c in cats:
            w.writerow([c,len(d[c]["paths"]),len(h[c]["paths"]),*(r[k][c] for k in NAMES),
                        dev_ap(c,r["previous"][c]),dev_ap(c,winner(c)),stress(c,winner(c)),d[c]["repeat"]["kind"],
                        *(agreement(c,k) for k in ("best_ap","core","stable")),wc(c),*(ap(c,k) for k in NAMES),delta(c),
                        gate["sources"][c],gate["recipe"][c],gate["per_class"][c]["pixel_ap"]*100,
                        gate["per_class"][c]["pixel_ap"]*100-ap(c,"previous")])
    m=s["macro"]
    new=m["stable"]["pixel_ap"]*100
    change=new-100*m["previous"]["pixel_ap"]
    lines=[]
    add=lines.append
    add("# 硅片与小样本选型复核\n")
    gate_ap=gate["macro"]["pixel_ap"]*100
    gains=[ap(c,"gate")-ap(c,"previous") for c in cats]
    improved=sum(x>1e-6 for x in gains)
    worse=sum(x< -1e-6 for x in gains)
    add(f"固定 29 类、448 张保留图。主方案像素 AP {new:.3f}%，相对上轮 {change:+.3f} 个百分点。"
        f"加入一致率回退后为 **{gate_ap:.3f}%**，相对上轮 {gate_ap-100*m['previous']['pixel_ap']:+.3f} 个百分点，"
        f"距目标还差 {60-gate_ap:.3f} 个百分点。回退后 {improved} 类提升、{worse} 类下降、{29-improved-worse} 类持平。"
        "这是公开数据的本地划分，不能据此推算官方排名。\n")
    add("| 指标 | 55.28% 基线 | 少量候选 | 主方案 | 一致率回退 | 回退较基线（百分点） |")
    add("|---|---:|---:|---:|---:|---:|")
    for k,t in LABELS.items():
        a,b,g=[m[z][k]*100 for z in NAMES]
        v=gate["macro"][k]*100
        add(f"| {t} | {a:.3f}% | {b:.3f}% | {g:.3f}% | {v:.3f}% | {v-a:+.3f} |")
    up=sum(delta(c)>1e-6 for c in cats)
    down=sum(delta(c)<-1e-6 for c in cats)
    add(f"\n回退前的主方案像素 AP 提升 {up} 类，下降 {down} 类，持平 {29-up-down} 类。整图输出沿用 wCoat。五项加权按像素 AP、像素 F1、AUPRO、整图 AP、整图 F1 分别取 13、13、6、9、9，再除以 50。\n")
    add("## 硅片\n")
    add(f"硅片共 {len(d[SIL]['paths'])} 张开发图、{len(h[SIL]['paths'])} 张保留图。上轮选 {r['previous'][SIL]}，本轮主方案选 {winner(SIL)}。"
        f"保留集上，原始 wCoat 为 {wc(SIL):.2f}%，上轮为 {ap(SIL,'previous'):.2f}%，主方案为 {ap(SIL,'stable'):.2f}%，"
        f"相对上轮 {delta(SIL):+.2f} 个百分点，对 29 类平均值贡献 {delta(SIL)/29:+.3f} 个百分点。\n")
    add("| 开发候选 | 原 20 张 AP | 新增 24 张 AP | 共 44 张 AP | 相对 wCoat 最差子集差（百分点） |")
    add("|---|---:|---:|---:|---:|")
    for k in dict.fromkeys(["baseline","tiles","fusion","gentle",r["core"][SIL],winner(SIL)]):
        a,b,g=[d[SIL]["metrics"][k][i]["ap"]*100 for i in ("previous","extra","all")]
        add(f"| {k} | {a:.2f}% | {b:.2f}% | {g:.2f}% | {stress(SIL,k):+.2f} |")
    add("\n## 附加回退实验\n")
    add("在前 6 类开发图算完、保留集启动前锁定[回退规则](../../src/wht_tiles/repeat_gate.py)。重选一致率达到 60% 用主方案，否则检查少量候选，仍不足 60% 则回到原始 wCoat。"
        "本轮保留图全部按检索正确路由，可复用相同输入的整类评测结果计算这一对照，无需再次推理。"
        "该规则受硅片开发结果启发，单列为探索性对照。[配方和五项指标](gate.json)。\n")
    gp=gate["macro"]["pixel_ap"]*100
    gs=gate["per_class"][SIL]["pixel_ap"]*100
    add(f"回退实验的像素 AP 为 {gp:.3f}%，相对上轮 {gp-100*m['previous']['pixel_ap']:+.3f} 个百分点。"
        f"硅片为 {gs:.2f}%。各来源类别数为 {dict(Counter(gate['sources'].values()))}。\n")
    add("硅片和电池极耳切到少量候选中的全图方案。另一个类别 wafer2 直接使用上一轮归档的原始全图结果。"
        "这三类分别相对回退前变化 "
        + "、".join(f"{ap(c,'gate')-ap(c,'stable'):+.2f}" for c in (SIL,"battery_tab2","wafer2"))
        + " 个百分点。回退同样可能损失精度。\n")
    add("在服务器实验目录用 `../../../.venv/bin/python verify_gate.py` 只根据开发记录生成[推理配方](recipe.json)，再逐类核对检索结果、输入路径、旧版分数和回退指标。"
        "使用 `stable_maps.predict(model, image, recipe)` 时传入读取后的配方字典，模型使用同一份 TiledMatcher。\n")
    add("## 选型稳定性\n")
    add("下表每次拿掉一张或一折后，从头重算候选分数和全部筛选条件。报告重选结果与该方法在完整开发样本上选择一致的频率，各类等权。最高 AP 参考只在相同候选中按 AP 直接选，不能当作上一版的综合评分规则。一致率只衡量选型敏感度，无法代替保留集精度。\n")
    add("| 开发组 | 类别数 | 直接选最高 AP | 少量候选 | 主方案 |")
    add("|---|---:|---:|---:|---:|")
    for t,sel in [("少于 20 张，逐张留出",small),("至少 20 张，分层留一折",[c for c in cats if c not in small])]:
        a,b,g=[mean(agreement(c,k) for c in sel) for k in ("best_ap","core","stable")]
        add(f"| {t} | {len(sel)} | {a:.2f}% | {b:.2f}% | {g:.2f}% |")
    add("\n| 小样本类别 | 开发张数 | 直接选最高 AP 一致率 | 主方案一致率 | 主方案 | 保留图数 | 保留 AP 变化（百分点） |")
    add("|---|---:|---:|---:|---|---:|---:|")
    for c in small:
        add(f"| {c} | {len(d[c]['paths'])} | {agreement(c,'best_ap'):.1f}% | {agreement(c,'stable'):.1f}% | {winner(c)} | {len(h[c]['paths'])} | {delta(c):+.2f} |")
    add("\n## 保留集分组\n")
    add("| 分组 | 类别数 | 上轮 | 少量候选 | 主方案 | 一致率回退 | 回退较上轮（百分点） |")
    add("|---|---:|---:|---:|---:|---:|---:|")
    for t,sel in [("开发少于 20 张",small),("开发至少 20 张",[c for c in cats if c not in small]),
                  ("保留少于 10 张",low),("保留至少 10 张",[c for c in cats if c not in low]),("去掉硅片",[c for c in cats if c!=SIL])]:
        a,b,g,v=[mean(ap(c,k) for c in sel) for k in (*NAMES,"gate")]
        add(f"| {t} | {len(sel)} | {a:.2f}% | {b:.2f}% | {g:.2f}% | {v:.2f}% | {v-a:+.2f} |")
    add("\n| 类别 | 旧选型 | 回退后选型 | 保留张数 | 上轮 AP | 主方案 AP | 回退后 AP | 回退较上轮（百分点） |")
    add("|---|---|---|---:|---:|---:|---:|---:|")
    for c in sorted(cats,key=lambda c:ap(c,"previous")-ap(c,"gate")):
        v=ap(c,"gate")
        add(f"| {c} | {r['previous'][c]} | {gate['recipe'][c]} | {len(h[c]['paths'])} | {ap(c,'previous'):.2f}% | {ap(c,'stable'):.2f}% | {v:.2f}% | {v-ap(c,'previous'):+.2f} |")
    add("\n## 实验约束与复核\n")
    add("- 上轮是 [55.28% 裁图配方](../wht-tiles-55/README.md)。两种新策略均以原始 wCoat 全图热图作为每类的默认值。少量候选包含全图、两档融合、局部细节、暗线，主方案再加入粗尺度、正常模板残差、纹理、亮暗细节和整图置信度加权。纯裁图只用于诊断与旧版重放。")
    add("- 选型固定原 536 张开发图，以确定性哈希补齐每类最多 44 张，共 998 张。对比原样本和增量样本、分层留出一折、按缺陷类型留出。开发 AP 和 F1 用 16,384 档平方根量化直方图及 OpenCV 缩放近似。保留集逐图先还原原尺寸，再用比赛脚本缩放，沿用上轮精确浮点评测与 200 阈值 AUPRO。")
    add("- 至少 3 张缺陷图才允许切换，缺陷图 3–5、6–14、15 张及以上分别要求 AP 至少提升 2.5、1.5、1.0 个百分点。还要求留一折正收益率至少 80%，任一压力子集 AP 最多跌 2.5 个百分点，整体像素 F1 最多跌 1.5 个百分点。通过者按 AP 整体、子集中位数、最差子集和整体 F1 的增益加权选出，权重依次为 45%、35%、15%、5%。")
    add("- 29 类等权，webbing 没有保留图。448 张保留图在先前实验中已经看过，能检验已知问题，但不属于全新盲测。所有保留样本按正常库检索结果路由，无多数时用全图。不按保留集逐类拼最优。")
    add(f"- 本轮检索组与品类一致 {s['route_matches']}/448。与归档相比，旧版逐图整图分数最大绝对误差 {s['max_score_error']:.3g}，逐类指标最大误差 {s['max_replay_error']:.3g}。峰值分配显存 {s['peak_mib']:.0f} MiB。")
    add(f"- 选型文件 SHA-256 为 `{s['selection']}`。可查 [冻结配方](frozen.json)、[开发诊断](development.json)、[保留集结果](summary.json)、[分项表格](per_category.csv)。")
    add("- 服务器在 runs/stage6/wht_stable60_v1 目录运行 `../../../.venv/bin/python run_stable.py`，依赖同级 wht_tiles_55_v1、wht_vit_e4f4cea_448_v1 和原有数据。归档文件取回同名本地目录后，在仓库根目录运行 `python src/wht_tiles/report_stable.py` 复核。")
    (OUT/"README.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    print("\n".join(lines[:32]))


if __name__=="__main__":
    report(*read_bundle())
