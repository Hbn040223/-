"""Validate and summarize the calibration run without publishing data or checkpoints."""
import csv
import json
from pathlib import Path
import tarfile
from statistics import mean,median
from hashlib import sha256
from calibration_choice import decide,weighted

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"reports/wht-prototype"
RUN=ROOT/"runs/stage6/wht_prototype_v1"
NAMES={"clean":"wCoat 原版","full":"60.75% 版"}
LABEL={"A":"原距离","B":"均值比值","C":"收缩 Z 分数","D":"原距离与 C 各半"}


def sha(b):
    return sha256(b).hexdigest()


def audit():
    split_file=ROOT.parent/"项目记录/第二阶段/验证划分.json"
    split=json.loads(split_file.read_bytes())
    pilot=ROOT/"runs/stage6/wht_tiles_55_v1/dev536.json"
    with tarfile.open(RUN/"prototype.tar.gz") as f:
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
        assert fit["source"]==cfg["code"]["prototype.py"]
        for name,h in cfg["code"].items():
            assert h==sha(Path(__file__).with_name(name).read_bytes().replace(b"\r\n",b"\n"))
        prior=ROOT/"reports/wht-calibration"
        assert cfg["prior"]==sha((prior/"summary.json").read_bytes())
        old=json.loads((prior/"summary.json").read_bytes())
        prev=json.loads((prior/"fit.json").read_bytes())
        assert fit["order"]==prev["order"] and fit["records"]==prev["records"]
        for scale,row in fit["scales"].items():
            before=prev["scales"][scale]
            assert before["cells"]==row["previous"]["count"]==row["shared"]["count"]
            assert row["previous"]["observed"]<=row["shared"]["observed"]
            assert set(row["loo_mae"])==set(row["per_class"])==set(fit["records"])
            assert sum(v["shared"]["count"] for v in row["per_class"].values())==before["cells"]
            for c,v in row["per_class"].items():
                assert v["shared"]["maximum"]<=fit["records"][c]["images"]
        for c,row in s["pilot"]["per_class"].items():
            for a in ("full_A","clean_A"):
                assert all(abs(old["pilot"]["per_class"][c][a][k]-v)<1e-5 for k,v in row[a].items())
        assert set(json.loads(pilot.read_bytes()))<={r["image"] for r in split["development"]}
        lock=None
        active={"clean":list("ABCD"),"full":list("ABCD")}
        kept=["summary","fit"]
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
            (OUT/(name+".json")).write_bytes(blob(name))
    return s,fit,old,tables


def render(s,fit,old,tables):
    lines=["# 正常特征原型聚类与距离校准",""]
    add=lines.append
    data=s["pilot"]["per_class"]
    delta={c:100*(r["full_D"]["pixel_ap"]-r["full_A"]["pixel_ap"]) for c,r in data.items()}
    fine=fit["scales"]["fine"]["loo_mae"]
    better=[c for c in data if fine[c]["shared"][0]<fine[c]["previous"][0]]
    add("## 结论\n")
    add(f"两条分支都保留原距离。完整配方下，方案 D 相对 A 的像素 AP 平均变化为 {mean(delta.values()):+.3f} 个百分点，"
        f"中位变化为 {median(delta.values()):+.3f} 个百分点。去掉像素 AP 增益最大的 {max(delta,key=delta.get)} 后，"
        f"其余 28 类平均变化为 {mean(sorted(delta.values())[:-1]):+.3f} 个百分点。\n")
    add(f"29 类中有 {len(better)} 类的细尺度最近邻正常距离预测误差降低，其中仅 {sum(delta[c]>0 for c in better)} 类的像素 AP 同时上升。"
        "校准正常距离能改善均值估计，但缺陷定位取决于缺陷像素能否排在正常像素之前。后续应直接比较校准前后的高分误报与真实缺陷排序。\n")
    add("| 类别 | 细尺度正常距离误差相对变化 | 像素 AP 变化（百分点） |")
    add("|---|---:|---:|")
    for c in ("battery_tab2","air_conditioner_filter","ceramic_wafer","infusion_bottle_bottom5","silicon_piece1","battery_piece"):
        d=100*(fine[c]["shared"][0]/fine[c]["previous"][0]-1)
        add(f"| {c} | {d:+.2f}% | {delta[c]:+.3f} |")
    add("")
    add("## 统计覆盖与预测误差\n")
    add("按有效参考位置加权。每个位置对应自身或所属原型。一次训练查询在每个统计单元最多投一票。"
        "下表统计投票的训练图数，同图内重复命中先取平均。\n")
    add("| 尺度 | 统计单元 | 有效位置 | 得到观测 | 至少 8 张支持 | P10 / 中位 / P90 |")
    add("|---|---|---:|---:|---:|---:|")
    for scale,row in fit["scales"].items():
        for key,label in (("previous","独立位置"),("shared","共享原型")):
            r=row[key]
            add(f"| {scale} | {label} | {r['count']:,} | {100*r['observed']/r['count']:.2f}% | "
                f"{100*r['at_least_8']/r['count']:.2f}% | {r['p10']:g} / {r['median']:g} / {r['p90']:g} |")
    add("\n固定参考库与聚类结果，逐张从位置、原型、类别及总体统计中剔除本图投票。"
        "比较预测均值与该图实际距离的平均绝对误差。先对图内 Patch 平均，再对类内图片及 30 类依次等权平均。"
        "此项衡量正常距离预测能力，异常定位另用开发图验证。\n")
    add("| 尺度 | 距离 | 位置误差 | 原型误差 | 相对变化 | 误差降低类数 |")
    add("|---|---|---:|---:|---:|---:|")
    for scale,row in fit["scales"].items():
        for i,label in enumerate(("最近邻","前三均值")):
            err=row["loo_mae"].values()
            a,b=[mean(t[k][i] for t in err) for k in ("previous","shared")]
            wins=sum(t["shared"][i]<t["previous"][i] for t in err)
            add(f"| {scale} | {label} | {a:.6f} | {b:.6f} | {100*(b/a-1):+.2f}% | {wins}/30 |")
    add("")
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
    add("## 同一距离公式下，聚类相对上轮独立位置的变化\n")
    add("表中为同一批 536 张开发图上的百分点差。另列本轮相对原始距离 A 去掉最大增益类后的平均变化，只作诊断。\n")
    add("| 分支 | 公式 | 像素 AP | 整图 AP | 加权 | 加权中位数 | 相对 A 最大增益类 | 去掉该类后相对 A 加权 |")
    add("|---|---|---:|---:|---:|---:|---|---:|")
    for name,m in s["pilot"]["macro"].items():
        b,k=name.split("_")
        if k=="A":
            continue
        prev=old["pilot"]["macro"][name]
        diff=" | ".join(f"{100*(m[j]-prev[j]):+.3f}" for j in ("pixel_ap","image_ap","weighted"))
        data=s["pilot"]["per_class"]
        med=median(weighted(v[name])-weighted(old["pilot"]["per_class"][c][name]) for c,v in data.items())
        vs_a={c:weighted(v[name])-weighted(v[b+"_A"]) for c,v in data.items()}
        top=max(vs_a,key=vs_a.get)
        other=mean(v for c,v in vs_a.items() if c!=top)
        add(f"| {NAMES[b]} | {k} | {diff} | {100*med:+.3f} | {top} | {100*other:+.3f} |")
    add("\n## 可复现设置\n")
    add("- 仅使用 2,252 张正常训练图和原有 664 张参考图。每类独立进行球面 K-means。去掉位置和偏置通道及填充位置，粗细尺度分别设 128 和 256 个原型，固定初始化种子，迭代 8 轮。")
    add("- 训练查询按同产品检索，排除同模板参考图。推理时直接用最近邻参考位置查原型，无需输入类别标签。类别与全局先验保留上轮算法，局部统计按 8 张先验样本收缩。")
    add("- A 为原距离，B 为带全局锚点的均值比值，C 为加方差下限的正部 Z 分数，D 为 A 与 C 各半。同时修改整图和像素打分，保留其余处理。")
    add("- 五项加权按像素 AP/F1 各 13，整图 AP/F1 各 9，AUPRO 为 6，除以 50。分支晋级要求均值提高、过半数类别加权提高、两项 AP 各下降不超过 0.2 个百分点且至少一项提高 0.1 个百分点。")
    add(f"- 建库 {fit['seconds']:.1f} 秒，附加统计库 {fit['bytes']/2**20:.2f} MiB。开发子集两条 A 分支指标复现最大绝对误差 {s['pilot']['replay_error']:.2g}。60.75% 指历史保留集成绩，开发子集按本次 A 行比较。")
    add("- 在服务器 stage6 下的 wht_prototype_v1 中放置三个原型实验脚本，保留与上轮相同的相邻归档目录，创建空文件 ready 后执行 run_prototype.py。取回 prototype.tar.gz 后执行 report_prototype.py 可校验并重建本报告。")
    (OUT/"README.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


if __name__=="__main__":
    render(*audit())
    print("Verified",OUT)
