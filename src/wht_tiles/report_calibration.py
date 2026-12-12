"""Validate and summarize the calibration run without publishing data or checkpoints."""
import csv
import json
from pathlib import Path
import tarfile
from statistics import mean,median
from hashlib import sha256
from calibration_choice import decide,weighted

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"reports/wht-calibration"
RUN=ROOT/"runs/stage6/wht_calibration_v1"
NAMES={"clean":"wCoat 原版","full":"60.75% 版"}
LABEL={"A":"原距离","B":"均值比值","C":"收缩 Z 分数","D":"原距离与 C 各半"}


def sha(b):
    return sha256(b).hexdigest()


def audit():
    split_file=ROOT.parent/"项目记录/第二阶段/验证划分.json"
    split=json.loads(split_file.read_bytes())
    pilot=ROOT/"runs/stage6/wht_tiles_55_v1/dev536.json"
    with tarfile.open(RUN/"calibration.tar.gz") as f:
        def blob(k):
            return f.extractfile(k+".json").read()
        def load(k):
            return json.loads(blob(k))
        s=load("summary")
        fit=load("fit")
        cfg=s["config"]
        assert cfg["split"]==sha(split_file.read_bytes())
        assert cfg["base"]==sha((ROOT/"reports/wht-surface-60/frozen.json").read_bytes())
        assert cfg["stats"]==fit["sha"] and cfg["pilot"]==sha(pilot.read_bytes())
        assert len(fit["records"])==30
        assert sum(r["images"] for r in fit["records"].values())==2252
        assert sum(r["references"] for r in fit["records"].values())==664
        assert fit["source"]==cfg["code"]["calibration.py"]
        for name,h in cfg["code"].items():
            assert h==sha(Path(__file__).with_name(name).read_bytes().replace(b"\r\n",b"\n"))
        before=load("timing_before")
        after=load("timing_after")
        assert [x["image"] for x in before["rows"]]==[x["image"] for x in after["rows"]]
        for timing in (before,after):
            assert len({x["image"] for x in timing["rows"]})==60
            for name,v in timing["ms"].items():
                assert abs(v["mean"]-mean(x["ms"][name] for x in timing["rows"]))<1e-9
        assert set(json.loads(pilot.read_bytes()))<={r["image"] for r in split["development"]}
        lock=None
        active={"clean":list("ABCD"),"full":list("ABCD")}
        kept=["summary","fit","timing_before","timing_after"]
        tables={}
        for phase in ("pilot","development","holdout"):
            if not active:
                assert phase not in s
                continue
            part=s[phase]
            assert part["choices"]==active and part["replay_error"]<1e-5
            expect=json.loads(pilot.read_bytes()) if phase=="pilot" else [r["image"] for r in split[phase]]
            assert len(part["records"])==(30 if phase=="development" else 29)
            seen=[]
            for c,h in part["records"].items():
                key=phase+"/"+c
                rec=load(key)
                assert sha(blob(key))==h and rec["config"]==cfg and rec["selection"]==lock
                assert rec["metrics"]==part["per_class"][c] and rec["choices"]==active
                assert rec["paths"]==[p for p in expect if p.split("/")[0]==c]
                seen.extend(rec["paths"])
                for v in rec["scores"].values():
                    assert len(v)==len(rec["paths"])
            assert len(seen)==len(set(seen))==len(expect)==part["samples"] and set(seen)==set(expect)
            for key,m in part["macro"].items():
                for k,v in m.items():
                    target=weighted(m) if k=="weighted" else mean(a[key][k] for a in part["per_class"].values())
                    assert abs(v-target)<1e-10
            decision=decide(part["per_class"],active)
            for b,v in decision.items():
                assert v["selected"]==part["decision"][b]["selected"]
            tables[phase]=part
            if phase!="holdout":
                name=phase+"_decision"
                kept.append(name)
                lock=sha(blob(name))
                selected=load(name)
                assert selected["records"]==part["records"] and selected["decision"]==part["decision"]
                active=selected["selection"]
                assert active=={b:["A",v["selected"][-1]] for b,v in decision.items() if not v["selected"].endswith("_A")}
        OUT.mkdir(exist_ok=True,parents=True)
        for name in kept:
            if name.startswith("timing"):
                timing=load(name)
                for i,r in enumerate(timing["rows"],1):
                    r["category"]=r.pop("image").split("/")[0]
                    r["index"]=i
                (OUT/(name+".json")).write_text(json.dumps(timing,ensure_ascii=False,indent=2),encoding="utf-8")
            else:
                (OUT/(name+".json")).write_bytes(blob(name))
    return s,fit,before,after,tables


def render(s,fit,before,after,tables):
    lines=["# 局部正常距离校准 · 双基线消融",""]
    add=lines.append
    add("## 收益是否集中在少数类别\n")
    add("下表比较 D 与 A 在固定 536 张开发图上的五项加权差值，单位为百分点。去掉最大增益类只用于解释均值，对选型没有影响。\n")
    add("| 分支 | 平均 | 中位数 | 提升 / 下降 | 最大贡献类 | 该类变化 | 去掉该类后的平均 |")
    add("|---|---:|---:|---:|---|---:|---:|")
    for branch,label in NAMES.items():
        vals={c:100*(weighted(row[branch+"_D"])-weighted(row[branch+"_A"]))
              for c,row in tables["pilot"]["per_class"].items()}
        top=max(vals,key=vals.get)
        rest=mean(x for c,x in vals.items() if c!=top)
        up=sum(x>1e-5 for x in vals.values())
        down=sum(x< -1e-5 for x in vals.values())
        add(f"| {label} | {mean(vals.values()):+.3f} | {median(vals.values()):+.3f} | {up} / {down} | {top} | {vals[top]:+.3f} | {rest:+.3f} |")
    add("\n两条基线在去掉最大贡献类后均出现负收益。沿用原配方。下轮可在正常训练图内部检验共享邻域统计是否比单个参考位置更可靠，再决定是否进行开发集评测。\n")
    with (OUT/"per_category.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f)
        w.writerow(["phase","product","branch","rule","pixel_ap_pct","pixel_f1_pct","pixel_aupro_pct",
                    "image_ap_pct","image_f1_pct","weighted_pct","weighted_gain_pp"])
        for phase,part in tables.items():
            label={"pilot":"开发子集","development":"完整开发集","holdout":"保留集"}[phase]
            add(f"## {label} · {len(part['records'])} 类、{part['samples']} 张\n")
            add("| 分支 | 距离 | 像素 AP | 像素 F1 | AUPRO | 整图 AP | 整图 F1 | 五项加权 | 加权变化（百分点） | 加权提升类数 |")
            add("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
            keys=("pixel_ap","pixel_f1","pixel_aupro","image_ap","image_f1")
            for name,m in part["macro"].items():
                b,rule=name.split("_")
                ref=b+"_A"
                wins=sum(weighted(z[name])>weighted(z[ref])+1e-7 for z in part["per_class"].values())
                values=" | ".join(f"{100*m[k]:.3f}%" for k in (*keys,"weighted"))
                gain=100*(m["weighted"]-part["macro"][ref]["weighted"])
                add(f"| {NAMES[b]} | {rule} | {values} | {gain:+.3f} | {wins if rule!='A' else '—'} |")
                for c,r in part["per_class"].items():
                    w.writerow([phase,c,b,rule,*[100*r[name][k] for k in keys],100*weighted(r[name]),
                                100*(weighted(r[name])-weighted(r[ref]))])
            if phase!="holdout":
                for b,rule in part["decision"].items():
                    msg="保持原距离" if rule["selected"][-1]=="A" else "进入下一轮的方案为 "+rule["selected"][-1]
                    add(f"\n{NAMES[b]}{msg}。")
            add("")
    if "development" not in tables:
        add("两条分支均未通过开发子集门槛，未扩大到完整开发集，未查看新算法保留集指标。\n")
    elif "holdout" not in tables:
        add("完整开发集未通过门槛，未评测新算法的保留集成绩。\n")
    add("## 推理成本抽测\n")
    add("| 时间 | 方案 | 平均 ms | 中位 ms | P95 ms | 超过 100 ms 的张数 |")
    add("|---|---|---:|---:|---:|---:|")
    for label,tm in [("建库前",before),("建库后",after)]:
        for k,v in tm["ms"].items():
            add(f"| {label} | {k} | {v['mean']:.2f} | {v['median']:.2f} | {v['p95']:.2f} | {v['over100']}/60 |")
    add(f"\n共享 {before['gpu']}。每类取 1 张正常、1 张异常开发图，预热三次，交换测量顺序，前后同步 GPU。"
        "从已解码 RGB 开始，包含预处理、模型、后处理及阈值 0.5 的轮廓生成。排除模型加载、读盘、解码、写盘。"
        "只比较同组配对结果。此处的 60 张抽测无法代替全量官方计时。建库后逐图检查 A 与两条原始入口的分数和热图完全相同。\n")
    add("## 统计库与实现\n")
    add(f"使用 2,252 张正常训练图查询 664 张参考图。离线阶段按训练组检索，排除相同 RGB 模板，最多保留 12 张。"
        f"建库 {fit['seconds']:.1f} 秒，附加统计库 {fit['bytes']/2**20:.2f} MiB，本次进程峰值分配显存 {s['peak_mib']:.0f} MiB。\n")
    for key,row in fit["scales"].items():
        add(f"- {key} 的 {row['cells']:,} 个有效参考位置中，{row['observed']:,} 个有独立观测，占 {100*row['observed']/row['cells']:.2f}%。每个位置贡献图数中位值 {row['count_median']:.1f}。")
    add("\n按位置分别统计最近距离与近三均值，均归到最近参考 Patch。一张正常图落在同一参考位置的多次匹配先求平均再计一次。"
        "按尺度、训练组、参考位置逐级收缩一二阶矩。参考位置使用 n/(n+8) 的局部权重，训练组按累计观测数除以每张参考图的最大位置数后再用 n/(n+32)。"
        "无观测时退回先验。标准差的平方加入 0.16 倍该尺度全局方差。该方法只校准全图粗、细两层，额外四块裁图保留原距离。\n")
    add("设原距离为 d，局部均值为 μ，收缩后含底噪的标准差为 s，按尺度计算的全局统计为 μg、σg。\n")
    add("- A 保留 d。B 使用 d × 1.5μg / (μ + 0.5μg)。")
    add("- C 使用 σg × max(0, d − μ) / s。D 对 A 和 C 各取一半。所有结果限制在 0 到 1。")
    add("- 像素分支使用最近距离，整图分支使用近三均值，原有全图描述符新颖度和 RGB 加权保持不变。推理只从图像检索正常模板。\n")
    add("## 评测边界\n")
    add("固定 536 张旧开发子集，29 类等权，未包含 webbing。两条分支单独和各自 A 比较，"
        "不能将子集像素 AP 与过去 448 张保留图的 53.49% 和 60.75% 直接相减。"
        "五项加权按像素 AP、像素 F1、整图 AP、整图 F1、AUPRO 分别取 13、13、9、9、6，再除以 50。"
        "预设晋级条件为加权均值上升、超过半数类别加权提升、两项 AP 各自下降不超过 0.2 个百分点且至少一项提升 0.1 个百分点。"
        "满足条件时仅推进该分支加权收益最高的规则。既往保留集已使用过，不能当作新盲测。\n")
    add("使用同级 wht_tiles_55_v1、wht_vit_e4f4cea_448_v1、wht_stable60_v1、wht_focus60_v2、wht_surface60_v3 归档及 wht_global30_v4 对照。"
        "在新的 runs/stage6 运行目录放入六个实验模块和空的 ready、evaluate 文件，运行 `../../../.venv/bin/python run_calibration.py`。"
        "本地取回指标归档后，用 `python src/wht_tiles/report_calibration.py` 复核。\n")
    add("[逐类指标](per_category.csv) · [建库统计](fit.json) · [晋级记录](pilot_decision.json) · [汇总](summary.json) · [建库前计时](timing_before.json) · [建库后计时](timing_after.json)")
    (OUT/"README.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    print("\n".join(lines[:39]))


if __name__=="__main__":
    render(*audit())
