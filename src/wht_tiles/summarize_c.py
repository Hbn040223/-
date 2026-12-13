"""Summarize completed A/B products without discarding unusually slow samples."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean,median


def load(p):
    return json.loads(p.read_bytes())


def table(path, rows):
    with path.open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    root=parser.parse_args().root
    runs=root/"03_runs"
    out=root/"04_reports"
    pair=runs/"paired"
    s=load(pair/"summary.json")
    info=load(pair/"run.json")
    cats=s["per_category"]
    rows=[]
    for k,v in cats.items():
        rows.extend(dict(category=k,**r) for r in load(pair/k/"samples.json"))
    if len(rows)!=s["n"] or len(set(r["image"] for r in rows))!=1760:
        raise ValueError("Incomplete benchmark")
    result=[dict(category=k,**v,saving_ms=v["ref_mean"]-v["fast_mean"]) for k,v in cats.items()]
    table(out/"categories.csv",result)
    table(out/"timing.csv",rows)
    table(out/"slowest.csv",sorted(rows,key=lambda r:-r["fast"])[:50])
    matched=sum(r["exact"] for r in rows)
    gain=(1-s["fast_mean"]/s["ref_mean"])*100
    faster=sum(r["fast"]<r["ref"] for r in rows)
    lines=["# 冻结双尺度方案实测","",
           f"每类独立预热后在 {info['device']} 上单张执行。原版与优化版各跑 {len(rows)} 张开发图，同一次解码，交替先后顺序。已解码 RGB 到轮廓，包含 GPU 同步，阈值 {info['threshold']}。排除预热、图片解码、写盘与离线评估。保留全部慢样本。",
           "",f"同一重建模型上，分数、原尺寸热图、轮廓逐图完全一致 {matched}/{len(rows)}。热图最大绝对差 {s['max_delta']:.8g}。本轮模型 SHA-256 为 {info['model']}。","","|路径|均值 ms|中位数 ms|P95 ms|最大值 ms|超过 100 ms|","|---|---:|---:|---:|---:|---:|"]
    for key,label in (("ref","原实现"),("fast","按需计算")):
        lines.append("|"+label+"|"+"|".join(f"{s[key+'_'+k]:.2f}" for k in ("mean","median","p95","max"))+f"|{s[key+'_over100']}|")
    lines+=["",f"相对原版的均值降幅为 {gain:+.2f}%，负值代表变慢。逐图有 {faster} 张变快，逐类有 {sum(r['saving_ms']>0 for r in result)} 类均值降低。两条路径共用模型，PyTorch 峰值分配 {s['peak_allocated_mib']:.1f} MiB。共享显卡有其他任务，单次计时不能视为正式平台验收。",""]
    for j in (0,1):
        group=[r for r in rows if r["first"]==j]
        delta=[r["ref"]-r["fast"] for r in group]
        lines.append(f"- {('原实现','优化版')[j]}先运行的 {len(group)} 张，原版减优化版的均值 {mean(delta):+.2f} ms，中位数 {median(delta):+.2f} ms。")
    lines+=["","## 优化后 P95 最慢的产品","","|产品|图片数|原均值 ms|新均值 ms|新 P95 ms|超时图数|","|---|---:|---:|---:|---:|---:|"]
    for r in sorted(result,key=lambda r:-r["fast_p95"])[:6]:
        lines.append(f"|{r['category']}|{r['n']}|{r['ref_mean']:.2f}|{r['fast_mean']:.2f}|{r['fast_p95']:.2f}|{r['fast_over100']}|")
    diag=out/"dev/diagnostic.json"
    if diag.exists():
        d=load(diag)
        lines+=["","## 开发集精度自检","","仅对优化输出计算，30 类等权。热图长边 512，OpenCV 双线性，掩码最近邻。缺少官方脚本，以下数值仅用于定位问题，不能等同官方结果。没有使用保留集。",""]
        for k,v in d["macro"].items():
            lines.append(f"- {k} 为 {100*v:.3f}%")
        lines+=["","按像素 AP 升序，优先检查以下类别：",""]
        for k,v in sorted(d["results"].items(),key=lambda x:x[1]["pixel_ap"])[:5]:
            lines.append(f"- {k}，像素 AP {100*v['pixel_ap']:.2f}%，{v['images']} 张。")
    (out/"本轮结果.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    main()
