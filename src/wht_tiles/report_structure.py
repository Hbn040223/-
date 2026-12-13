"""Audit replay, account for unchanged routing and build the local heatmap comparison."""
from collections import defaultdict
from statistics import mean
from hashlib import sha256
from pathlib import Path
import csv
import json
import tarfile
import cv2
import numpy as np
from heatmap_analysis import (ROOT,RUN,OUT,SPLIT,NAMES,LABELS,ev,digest,read,write,load,
                              ap,fp_breakdown,rgb,diagnose)
from structure_refine import refine_grid,restore,PRODUCTS
from calibration_choice import weighted
from view_heatmap import render

NEW=ROOT/"runs/stage6/wht_structure_v1"
KEYS=("pixel_ap","pixel_f1","pixel_aupro","image_ap","image_f1")


def audit():
    assert PRODUCTS==NAMES
    trial=read(NEW/"summary.json")
    cfg=trial["config"]
    assert cfg["source"]==digest(RUN/"summary.json")
    assert cfg["split"]==digest(SPLIT)
    for file,check in cfg["code"].items():
        assert sha256(Path(__file__).with_name(file).read_bytes().replace(b"\r\n",b"\n")).hexdigest()==check
    old=read(ROOT/"reports/wht-global-30/summary.json")
    assert old["config"]["base"]==cfg["base"] and old["config"]["split"]==cfg["split"]
    before=old["development"]
    assert before["samples"]==before["matches"]==1760 and len(before["per_class"])==30
    paths=defaultdict(list)
    for r in read(SPLIT)["development"]:
        paths[r["category"]].append(r["image"])
    with tarfile.open(ROOT/"runs/stage6/wht_global30_v4/global.tar.gz") as archive:
        for c,rows in paths.items():
            rec=json.load(archive.extractfile("development/"+c+".json"))
            assert rows==rec["paths"] and rec["config"]==old["config"]
            assert rec["routes"]==[c]*len(rows)
            assert rec["metrics"]["previous"]==before["per_class"][c]["previous"]
            if c in NAMES:
                prior=dict(zip(rows,rec["scores"],strict=True))
                for phase in ("pilot","extra"):
                    r=read(RUN/(phase+str(NAMES.index(c))+".json"))
                    assert r==read(RUN/"summary.json")[phase+str(NAMES.index(c))]
                    assert set(r["groups"])=={c}
                    assert max(abs(prior[k]-s) for k,s in zip(r["paths"],r["scores"],strict=True))<1e-6
    return before,trial


def score_view(j,phase):
    info,a,p,b,m=load(phase,j)
    views=[]
    for i,path in enumerate(info["paths"]):
        # Only RGB and retrieved product enter the offline replica. Per-image masks are evaluation only.
        im=rgb(path)
        grid=refine_grid(info["groups"][i],a[i],im)
        native=restore(grid,im.shape[1::-1])
        new=ev._resize_amap(native,*grid.shape) if native.shape!=grid.shape else native
        views.append(new.astype("f"))
    return info,a,p,b,np.stack(views),m


def examples(info,a,p,b,n,m,*,weakest_only=False):
    items=[]
    for i,x in enumerate(m):
        if x.any():
            scores=[ap(u[i],x) for u in (a,b,n)]
            items.append((i,scores[1]-scores[0],scores[2]-scores[0]))
    # Show the strongest within-image regression of the old gate, plus the weakest new result.
    first=min(items,key=lambda v:v[1])[0]
    second=min((t for t in items if t[0]!=first),key=lambda v:v[2])[0]
    cases=[]
    indices=(min(items,key=lambda v:v[2])[0],) if weakest_only else (first,second)
    for i in indices:
        path=info["paths"][i]
        image=cv2.resize(rgb(path),m[i].shape[::-1],interpolation=cv2.INTER_AREA)
        cases.append(dict(category=info["category"],image=path,rgb=image,mask=m[i],base=a[i],
                          prob=p[i],old=b[i],new=n[i]))
    return cases


def metrics(before,trial):
    from evaluate_full import pixel_metrics
    result={}
    cases=[]
    for j,c in enumerate(NAMES):
        print("checking",c,flush=True)
        pilot=score_view(j,"pilot")
        cases.extend(examples(*pilot))
        extra=score_view(j,"extra")
        if c=="ceramic_wafer":
            cases.extend(examples(*extra,weakest_only=True))
        summary={}
        for phase,(info,a,p,b,n,m) in (("pilot",pilot),("extra",extra)):
            scores=dict(A=info["metrics"]["A"],B=info["metrics"]["B"],new=trial["metrics"][c][phase])
            errors={k:abs(ap(x,m)-scores[k]["pixel_ap"]) for k,x in zip(scores,(a,b,n))}
            assert max(errors.values())<1.e-4,(c,phase,errors)
            assert all(len({v[key] for v in scores.values()})==1 for key in ("image_ap","image_f1"))
            cases_ap=[dict(index=i,pixels=int(t.sum()),A=ap(a[i],t),B=ap(b[i],t),new=ap(n[i],t))
                      for i,t in enumerate(m) if t.any()]
            summary[phase]=dict(scores=scores,n=len(m),positives=len(cases_ap),within_image=cases_ap,
                                replay_error=errors,at70={k:fp_breakdown(x,m) for k,x in zip(scores,(a,b,n))})
        masks=list(pilot[-1])+list(extra[-1])
        base=before["per_class"][c]["previous"]
        for idx,expected in ((1,base),(4,trial["metrics"][c]["combined"])):
            z=np.concatenate((pilot[idx],extra[idx]))
            assert abs(ap(z,np.stack(masks))-expected["pixel_ap"])<1.e-4
        prev=pixel_metrics(list(pilot[3].astype("d"))+list(extra[3].astype("d")),masks,ev)
        for key in ("image_ap","image_f1"):
            prev[key]=base[key]
        summary["combined"]=dict(scores=dict(A=base,B=prev,new=trial["metrics"][c]["combined"]),n=len(masks))
        result[c]=summary
        del pilot,extra,z,masks,a,p,b,n,m
    updated={c:(result[c]["combined"]["scores"]["new"] if c in result else row["previous"])
             for c,row in before["per_class"].items()}
    revised={k:mean(r[k] for r in updated.values()) for k in KEYS}
    revised["weighted"]=weighted(revised)
    baseline=before["macro"]["previous"]
    assert all(abs(revised[k]-baseline[k])<1e-7 for k in ("image_ap","image_f1"))
    payload=dict(per_class=result,full30=dict(A=baseline,new=revised),config=trial["config"],
                 server_report=digest(NEW/"summary.json"),historical=digest(ROOT/"reports/wht-global-30/summary.json"))
    write(OUT/"summary.json",payload)
    render(cases,RUN/"heatmaps.html")
    return payload


def report(payload):
    classes=payload["per_class"]
    diag=read(OUT/"diagnosis.json")
    a=payload["full30"]["A"]
    b=payload["full30"]["new"]
    lines=["# 瓶底、陶瓷片和滤网的定位修正",""]
    def add(s=""):
        lines.append(s)
    add(f"30 类开发集像素 AP 从 {a['pixel_ap']*100:.3f}% 提高到 {b['pixel_ap']*100:.3f}%，"
        f"增加 {(b['pixel_ap']-a['pixel_ap'])*100:.3f} 个百分点。服务器逐张重跑了三类共 220 张，"
        "其余 27 类沿用归档结果。逐图检查原模型路由，另外 1,540 张均不会进入新分支。")
    add()
    add("先在固定开发子集中的 60 张上诊断并选定参数，再检查其余 160 张开发图。后者没有参与本轮选型，"
        "历史实验使用过这些数据。此次没有使用 448 张保留图，也没有改变整图评分。")
    add()
    add("## 为什么旧分割头降低了 AP")
    add()
    add("原热图记为 H，旧分割头输出扰动概率 P，旧轻度融合为 H × (0.62 + 0.38P)。"
        "所有像素同比例降分不会改变 AP。这里的关键是同一张图内和图与图之间的相对排名发生了变化。")
    add()
    add("对每类最初 20 张图，先用基线达到 70% 像素召回率的阈值圈出真阳性和误报，在这两组固定像素上比较实际保留的分数。"
        "随后对每个方法分别找回 70% 召回率，统计超过或达到对应阈值的背景像素数。背景含正常图及异常图中的未标注区域。")
    add()
    add("| 产品 | 真阳性平均保留 | 误报平均保留 | 原版误报像素 | 旧融合 | 新算法 | 旧融合单图 AP 下降 |")
    add("|---|---:|---:|---:|---:|---:|---:|")
    for c,d in diag.items():
        rec=classes[c]["pilot"]["at70"]
        n=sum(r["delta"]<0 for r in d["images"])
        add(f"| {LABELS[c]} | {100*d['defects']['retention']:.2f}% | {100*d['false_alarms']['retention']:.2f}% | "
            f"{rec['A']['fp']:,} | {rec['B']['fp']:,} | {rec['new']['fp']:,} | {n}/{len(d['images'])} |")
    add()
    add("## 热图证据和修正")
    add()
    add("- **瓶底**。002.png 里外圈反光在 P 上呈连续亮弧，多处标注的小异物响应弱。"
        "在这张图上，超过真缺陷中位分的背景像素从 78 增至 173，修正后为 33。"
        "新方法对紧凑暗斑做部分闭运算填补空洞，比较局部与较大邻域的热度，削弱大范围环形响应，并用带下限的全图均值减轻跨图漂移。")
    add("- **陶瓷片**。035.png 的细长裂纹在原热图中连成线，在 P 上接近背景，圆斑与边角反而较亮。"
        "沿横纵方向分别聚合 25 像素的连续响应，再减去横跨裂纹的 7 像素邻域均值。保留部分原响应，减少细线断裂。短裂纹和斜裂纹仍需关注。")
    add("- **滤网**。052.png 的标注覆盖一整段倾斜格栅。P 在明亮的正常栅格交界处散布高分点，对变形内部打分较低。"
        "由灰度梯度的结构张量估计局部斜率，比较全图中位斜率，增强偏斜位置后按区域平滑。"
        "在最初 20 张中，纯正常图误报像素从原版 9,456 增至旧融合 12,460，新算法降至 648。")
    add()
    add("新入口从原版直接计算，不加载旧分割头。分支由正常参考图检索投票决定。推理只接收输入图像和冻结的模型资源，"
        "不使用文件名、真实类别或标注。空间处理统一使用长边 512 的网格，再还原至输入尺寸交给评测脚本。")
    add()
    add("## 像素 AP 对照")
    add()
    add("| 范围 | 产品 | 张数 | 原版 | 旧融合 | 新算法 | 较原版变化（百分点） |")
    add("|---|---|---:|---:|---:|---:|---:|")
    with (OUT/"comparison.csv").open("w",encoding="utf-8-sig",newline="") as fp:
        w=csv.writer(fp)
        w.writerow(["split","category","n","version",*KEYS,"weighted"])
        for phase,label in (("pilot","诊断"),("extra","额外复核"),("combined","合并")):
            for c,r in classes.items():
                s=r[phase]["scores"]
                pts=[100*s[k]["pixel_ap"] for k in ("A","B","new")]
                add(f"| {label} | {LABELS[c]} | {r[phase]['n']} | {pts[0]:.3f}% | {pts[1]:.3f}% | {pts[2]:.3f}% | {pts[2]-pts[0]:+.3f} |")
                for k,v in s.items():
                    w.writerow([phase,c,r[phase]["n"],k,*[v[q] for q in KEYS],weighted(v)])
    add()
    add("合并时把同类所有像素重新排序计算 AP，不对两批 AP 做平均。原版和新方法的主结果来自原尺寸推理。"
        "旧融合的合并值从缓存的 32 位热图重算。单图 AP 只用于定位退步案例。")
    add()
    add("## 额外 160 张中的误报和局部退步")
    add()
    add("| 产品 | 原版误报像素 | 新算法误报像素 | 新算法单图 AP 提高 | 新算法单图 AP 下降 |")
    add("|---|---:|---:|---:|---:|")
    for c,r in classes.items():
        extra=r["extra"]
        fp=extra["at70"]
        gain=[x["new"]-x["A"] for x in extra["within_image"]]
        add(f"| {LABELS[c]} | {fp['A']['fp']:,} | {fp['new']['fp']:,} | "
            f"{sum(x>1e-7 for x in gain)}/{len(gain)} | {sum(x<-1e-7 for x in gain)}/{len(gain)} |")
    add()
    add("以上按每类各自达到 70% 像素召回率统计。单图只看有缺陷的图，类级 AP 还包含纯正常图和跨图排序。"
        "瓶底额外样本仅 14 张，其中异常 7 张。滤网靠近标注边缘的部分误报会因平滑而增多。")
    add()
    add("**极小裂纹退步**。复核后按面积检查，额外陶瓷片中有 4 张在评测网格上只剩 6～9 个标注像素，"
        "这 4 张的单图 AP 均下降。205.png 的 7 个标注像素对应的单图 AP 从 70.49% 降至 17.22%。"
        "25 像素方向聚合可能淹没孤立的短响应。样本量很小，这一分组仅供诊断。保留本次冻结参数，下一轮可用独立数据评估短尺度分支。")
    add()
    add("## 全部 30 类开发集")
    add()
    add("| 1,760 张 | 像素 AP | 像素 F1 | AUPRO | 整图 AP | 整图 F1 | 五项加权 |")
    add("|---|---:|---:|---:|---:|---:|---:|")
    for label,v in (("原版",a),("三类修正",b)):
        add(f"| {label} | "+" | ".join(f"{v[k]*100:.3f}%" for k in (*KEYS,"weighted"))+" |")
    add()
    add("按类别等权。三类专项修正没有改变其余 27 类，不能据此声称多数类别获益。保留为单独的候选版本，"
        "原有 60.75% 来自另一批保留图，本轮未更新这一数值。仍缺官方环境下的单图计时、容器和隐藏测试验证。")
    add()
    add("## 复现和查看")
    add()
    add("- 在服务器 stage6 目录中，先用 wht_heatmap_v1 的 run_heatmap.py 与 diagnose_heatmaps.py 导出热图，"
        "再用 wht_structure_v1 的 run_structure.py、structure_study.py 与 structure_refine.py 验证原尺寸单图入口。"
        "两个实验均依赖相邻的历史归档。各自在目录放置 ready 标记，用项目虚拟环境运行。")
    add("- 取回前者的 6 对 NPZ/JSON 和 summary.json，以及后者的 summary.json。"
        "保留项目中的历史评测脚本、全量归档和开发集划分，执行 python src/wht_tiles/report_structure.py。"
        "报告会检查代码和输入清单哈希，复算 A/B 和结构修正后的像素 AP。")
    add("- 本地对照页位于 runs/stage6/wht_heatmap_v1/heatmaps.html。每类先展示旧融合导致单图 AP 降幅最大的案例，"
        "再展示剩余案例中新算法相对基线表现最弱的一张。陶瓷片 3 额外展示复核阶段降幅最大的 205.png。"
        "仅用于诊断，嵌入原图的查看页与热图缓存不进入 Git。")
    (OUT/"README.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


if __name__=="__main__":
    diagnose()
    report(metrics(*audit()))
