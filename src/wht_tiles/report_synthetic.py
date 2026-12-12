"""Validate and summarize the self-supervised segmentation experiment without publishing data or checkpoints."""
import csv
import json
from pathlib import Path
import tarfile
from statistics import mean,median
from hashlib import sha256
from calibration_choice import decide,weighted

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"reports/wht-synthetic"
RUN=ROOT/"runs/stage6/wht_synthetic_v1"
NAMES={"clean":"wCoat 原版","full":"60.75% 版"}



def sha(b):
    return sha256(b).hexdigest()


def audit():
    split_file=ROOT.parent/"项目记录/第二阶段/验证划分.json"
    split=json.loads(split_file.read_bytes())
    pilot=ROOT/"runs/stage6/wht_tiles_55_v1/dev536.json"
    with tarfile.open(RUN/"synthetic.tar.gz") as f:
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
        if (RUN/"synthetic.pt").is_file():
            assert sha((RUN/"synthetic.pt").read_bytes())==fit["sha"]
        assert len(fit["references"])==30 and sum(fit["references"].values())==664
        assert sum(fit["unique"].values())==652 and fit["unique"]["webbing"]==7
        assert {c for c,n in fit["unique"].items() if n!=fit["references"][c]}=={"webbing"}
        assert fit["epochs"]==len(fit["curve"])==16 and fit["strength"]=={"A":0.,"B":.38,"C":.75}
        assert fit["source"]==cfg["code"]["synthetic.py"]
        for name,h in cfg["code"].items():
            assert h==sha(Path(__file__).with_name(name).read_bytes().replace(b"\r\n",b"\n"))
        prior=ROOT/"reports/wht-calibration"
        assert cfg["prior"]==sha((prior/"summary.json").read_bytes())
        old=json.loads((prior/"summary.json").read_bytes())
        prev=json.loads((prior/"fit.json").read_bytes())
        assert fit["order"]==prev["order"]
        assert fit["references"]=={c:r["references"] for c,r in prev["records"].items()}
        for c,row in s["pilot"]["per_class"].items():
            for a in ("full_A","clean_A"):
                assert all(abs(old["pilot"]["per_class"][c][a][k]-v)<1e-5 for k,v in row[a].items())
        assert set(json.loads(pilot.read_bytes()))<={r["image"] for r in split["development"]}
        lock=None
        active={"clean":list("ABC"),"full":list("ABC")}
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
                for k in ("image_ap","image_f1"):
                    assert len({m[k] for m in rec["metrics"].values()})==1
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
    lines=["# 正常特征自监督分割头 · 双基线实验",""]
    add=lines.append
    add("## 本轮结论\n")
    if "development" not in tables:
        add("保留冻结模型。轻度融合改善了部分产品的定位，完整配方下的平均像素 AP、像素 F1 和五项加权均下降。分割头的训练损失下降没有转化为真实缺陷上的稳定收益。\n")
    add("融合系数始终不超过 1，分割头只能降低各位置得分或保持原值。若缺陷位置受到的抑制强于正常位置，缺陷排名就会下降。"
        "以下展示同一开发子集上的完整配方，判断具体误抑制区域还需逐图检查。\n")
    add("| 产品 | 基线像素 AP | 轻度融合 | 强融合 |")
    add("|---|---:|---:|---:|")
    for c in ("battery_piece","chip1","iron_lattice","silicon_piece1","ceramic_wafer","air_conditioner_filter","cloth3","infusion_bottle_bottom5"):
        v=s["pilot"]["per_class"][c]
        add(f"| {c} | "+" | ".join(f"{100*v['full_'+k]['pixel_ap']:.3f}%" for k in "ABC")+" |")
    add("")
    add("## 设计与判定\n")
    add("仅更新轻量分割头。冻结 DINOv2、参考库、原始热图与整图评分逻辑。训练时按类内模板内容去重，664 条记录得到 652 个不同模板，织带类由 19 条降为 7 个。每张最多取 6 张不同的同类近邻，排除同模板。"
        "训练使用灰度残差、正常波动和三个尺度的带通特征。局部随机场加到残差特征，20% 概率保留全部特征。"
        "标签来自随机场的阈值区域。没有读取开发样本训练，没有构建工业缺陷图像集。由于带通滤波是线性运算，"
        "这种残差扰动等价于给查询灰度图叠加同样的随机场再计算特征。赛前仍需确认官方对这类增强的解释。\n")
    add(f"固定种子 {fit['seed']}，每轮每模板取一个 {fit['side']} × {fit['side']} 局部块，训练 {fit['epochs']} 轮。"
        f"参数量 {fit['parameters']:,}，权重文件 {fit['bytes']/1024:.1f} KiB，训练用时 {fit['seconds']:.1f} 秒。"
        f"首末轮目标损失 {fit['curve'][0]['loss']:.4f} → {fit['curve'][-1]['loss']:.4f}。\n")
    add("推理以参考检索的前 6 张模板构建特征，模型切换到 eval。设原热图 H，预测扰动概率 P。"
        "融合热图为 H × (1 − α + αP)。A 保持基线，B 取 α = 0.38，C 取 α = 0.75。各组使用相同整图评分。\n")
    add("选型使用各类别等权平均。像素 AP/F1 各占 13，整图 AP/F1 各占 9，AUPRO 占 6，除以 50。"
        "分支加权均值须提高，过半类别加权获益，像素和整图 AP 下降均不超过 0.2 个百分点且至少有一项提高 0.1 个百分点。"
        "60.75% 是历史保留集成绩，各阶段应与本阶段 A 对照。\n")
    with (OUT/"per_category.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f)
        w.writerow(["phase","product","branch","rule","pixel_ap_pct","pixel_f1_pct","pixel_aupro_pct",
                    "image_ap_pct","image_f1_pct","weighted_pct","weighted_gain_pp"])
        for phase,part in tables.items():
            label={"pilot":"开发子集","development":"完整开发集","holdout":"保留集"}[phase]
            add(f"## {label} · {len(part['records'])} 类、{part['samples']} 张\n")
            add("| 分支 | 融合 | 像素 AP | 像素 F1 | AUPRO | 整图 AP | 整图 F1 | 五项加权 | 加权变化（百分点） | 加权提升类数 |")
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
                    msg="未通过本阶段门槛，保持原热图" if rule["selected"][-1]=="A" else "进入下一轮的方案为 "+rule["selected"][-1]
                    add(f"\n{NAMES[b]}{msg}。")
            add("")
    if "development" not in tables:
        add("两条分支均未通过开发子集门槛，未扩大到完整开发集，未查看新算法保留集指标。\n")
    elif "holdout" not in tables:
        add("完整开发集未通过门槛，未评测新算法的保留集成绩。\n")
    add("## 开发子集的像素 AP 变化\n")
    add("单位为百分点，去掉最大收益类别仅用于观察均值稳定性。\n")
    add("| 分支 | 融合 | 平均 | 中位数 | 提高类数 | 最大收益 | 最大回退 | 去掉最大收益后 |")
    add("|---|---|---:|---:|---:|---|---|---:|")
    for name in s["pilot"]["macro"]:
        b,k=name.split("_")
        if k=="A":
            continue
        d={c:100*(v[name]["pixel_ap"]-v[b+"_A"]["pixel_ap"]) for c,v in s["pilot"]["per_class"].items()}
        top=max(d,key=d.get)
        low=min(d,key=d.get)
        other=mean(v for c,v in d.items() if c!=top)
        add(f"| {NAMES[b]} | {k} | {mean(d.values()):+.3f} | {median(d.values()):+.3f} | "
            f"{sum(v>0 for v in d.values())} | {top} {d[top]:+.3f} | {low} {d[low]:+.3f} | {other:+.3f} |")
    add("\n## 复核\n")
    add(f"开发子集两条 A 分支相对历史结果的最大绝对误差为 {s['pilot']['replay_error']:.2g}。"
        f"本次进程峰值分配显存 {s['peak_mib']:.0f} MiB。实验耗时包含多个候选方案和评测，不能用来验收单图推理。\n")
    add("服务器 stage6 下新建独立目录，放入 run_synthetic.py、synthetic.py、synthetic_study.py，"
        "保留相邻的历史归档目录，创建 ready 空文件后运行 run_synthetic.py。取回 synthetic.tar.gz 后运行 report_synthetic.py 复核。")
    (OUT/"README.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


if __name__=="__main__":
    render(*audit())
    print("Verified",OUT)
