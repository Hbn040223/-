"""Build development diagnostics from frozen scores. Keep RGB previews out of Git."""
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np

from heatmap_analysis import ROOT, RUN, SPLIT, OUT, digest, ev, load, read, rgb
from shortcrack_metrics import group_mask, single_ap, at70, subsets, METHODS
from shortcrack import protect_grid, LONG_PEAK
from structure_refine import CERAMIC, crack, restore
import view_heatmap as ui

HERE = RUN.parent/"wht_shortcrack_v1"
REPORT = ROOT/"reports/wht-shortcrack"
GROUPS = dict(micro="微小", long="长裂纹", middle="中间组", normal="正常", all="全部")
LABELS = dict(raw="原始热图", long="25 像素", boost="直接补分", protected="短尺度保护")


def dev_rows():
    return [r for r in read(SPLIT)["development"] if r["category"]==CERAMIC]


def omit_one(fields,groups):
    """Influence diagnostic only. Each run retains the same negative image pool."""
    selected = subsets(groups)["micro"]
    scores = []
    for skip in selected:
        if groups[skip]!="micro":
            continue
        masks,before,after = zip(*(fields[i] for i in selected if i!=skip))
        mask = np.stack(masks)
        scores.append(dict(omitted=skip,long=single_ap(np.stack(before),mask),
                           protected=single_ap(np.stack(after),mask)))
    return scores


def fixed_threshold(grids,items):
    """Use the same operating point for all images, with no knowledge of crack size."""
    groups = [r["group"] for r in items]
    fields = [grids[i] for i in range(len(items))]
    masks, old, new = zip(*fields)
    threshold = at70(old,masks)["threshold"]
    result = {}
    for name, ids in subsets(groups).items():
        labels = np.stack([masks[i] for i in ids])
        result[name] = {k:single_ap(np.stack([a[i] for i in ids]),labels)
                        for k,a in (("long",old),("protected",new))}
    operating = {}
    for group in Counter(groups):
        pairs = [t for t,g in zip(fields,groups,strict=True) if g==group]
        m,b,a = map(np.stack,zip(*pairs))
        counts = dict(area=int(m.sum()))
        for key,arr in (("long",b),("protected",a)):
            active = arr>=threshold
            counts[key] = dict(tp=int((active&m).sum()),fp=int((active&~m).sum()),
                               hits=int((active&m).any(axis=(1,2)).sum()),
                               fired=int(active.any(axis=(1,2)).sum()))
        counts["added_fp"] = int(((b<threshold)&(a>=threshold)&~m).sum())
        counts["removed_fp"] = int(((b>=threshold)&(a<threshold)&~m).sum())
        operating[group] = counts
    return dict(threshold=threshold,by_group=operating,ap=result,omit=omit_one(fields,groups))


def native_grid(field,size):
    return ev._resize_amap(restore(field,size),*field.shape)


def diagnostics():
    """Rebuild the candidate on the archived 512 grid independently of the GPU replay."""
    subset = {}
    idx = {r["image"]:i for i,r in enumerate(dev_rows())}
    examples = {}
    grids = {}
    for phase in ("pilot","extra"):
        info, base, _, _, labels = load(phase,1)
        for path,h,mask in zip(info["paths"],base,labels,strict=True):
            i = idx[path]
            im = rgb(path)
            group = group_mask(mask)
            long_map = crack(h)
            protected = protect_grid(h,im)
            changed = not np.array_equal(long_map,protected)
            item = dict(index=i, group=group, area=int(mask.sum()), changed=changed,
                        gated=bool(long_map.max()>=LONG_PEAK), phase=phase,
                        image=Path(path).name)
            subset[i] = item
            old = native_grid(long_map,im.shape[1::-1])
            new = native_grid(protected,im.shape[1::-1]) if changed else old
            grids[i] = (mask,old,new)
            # Include the weakest long response and the strongest changed normal response.
            if group=="middle" or (group=="normal" and not changed):
                continue
            key = i if group=="micro" else group
            priority = -long_map.max() if group=="long" else protected.max()
            if key in examples and priority<=examples[key][0]:
                continue
            preview = cv2.resize(im,h.shape[::-1],interpolation=cv2.INTER_AREA)
            record = dict(category=CERAMIC,image=item["image"],rgb=preview,mask=mask,
                          base=h,old=old,new=new,prob=np.clip((new-old)*10,0,1))
            case = ui._pack(record)
            gray = cv2.cvtColor(preview,cv2.COLOR_RGB2GRAY).astype("f")
            detail = 128+12*(gray-cv2.blur(gray,(7,7)))
            case["detail"] = ui._encode(np.clip(detail,0,255).astype("u1"))
            case["peak"] = ui._anchor(new,~mask)
            case["title"] = GROUPS[group]+" "+Path(path).stem
            if group=="micro":
                item["preview_ap"] = [single_ap(a,mask) for a in (old,new)]
            examples[key] = (priority,case)
    assert set(subset)==set(range(len(idx))) and len(idx)==113
    cases = [examples[k][1] for k in sorted(subset,reverse=True) if k in examples]
    cases += [examples[k][1] for k in ("long","normal") if k in examples]
    show(cases)
    result = dict(items=[subset[i] for i in sorted(subset)],cases=[c["title"] for c in cases])
    result["fixed"] = fixed_threshold(grids,result["items"])
    (HERE/"diagnostics.json").write_text(json.dumps(result,ensure_ascii=False),encoding="utf-8")
    return result


def show(cases):
    html = ui._HTML
    changes = [("缺陷定位热图对照","陶瓷片短裂纹保护"),("旧融合背景峰值","保护后背景峰值"),
                ("旧融合在标注区域外","保护后在标注区域外"),("基线","原始热图"),
                ("旧融合","25 像素"),("优化后","短尺度保护"),("扰动概率 P","正向补分 ×10"),
                ("扰动概率","正向补分 ×10"),("locate(c.defect||c.peak,1);",
                 "locate(c.defect||c.peak,c.defect?c.zoom:6);"),
                ("图上读数按","本页用缓存重建，正向补分只显示增加量。图上读数按"),
                ("当前图缺少可比较的标注或背景。","正常样本没有缺陷标注，注意右侧热图的误报峰值。"),
                ('输入图像 <b id="where">','<span id="source"></span> <b id="where">'),
                ('<label><input type="checkbox" id="outline"',
                 '<label><input type="checkbox" id="detail" checked>局部对比度 ×12</label>'
                 '<label><input type="checkbox" id="outline"'),
                ('function makeLayers(){','''function makeLayers(){
  const detail=$("detail").checked?bytes(c.detail):null;
  $("source").textContent=detail?"局部灰度差 ×12":"输入图像";'''),
                ('a[j]=rgb[i*3];','if(detail){a[j]=a[j+1]=a[j+2]=detail[i];a[j+3]=255;continue;} a[j]=rgb[i*3];'),
                ('$("shared").onchange=','$("detail").onchange=$("shared").onchange='),
                ('正向补分只显示增加量。','正向补分只显示增加量。局部灰度差以 7×7 邻域均值为参照，仅用于显示。')]
    for a,b in changes:
        assert a in html,a
        html = html.replace(a,b)
    data = json.dumps(cases,ensure_ascii=False,separators=(",",":")).replace("<","\\u003c")
    HERE.mkdir(parents=True,exist_ok=True)
    (HERE/"heatmaps.html").write_text(html.replace("__CASES__",data),encoding="utf-8")


def audit(diag):
    path = HERE/"summary.json"
    data = read(path)
    previous = RUN.parent/"wht_structure_v1/summary.json"
    config = data["config"]
    assert config["parent"]==digest(previous)==read(OUT/"summary.json")["server_report"]
    assert config["recipe"]==digest(ROOT/"reports/wht-surface-60/frozen.json")
    assert config["split"]==digest(SPLIT)
    for name,h in {**read(previous)["config"]["code"],**config["code"]}.items():
        code = Path(__file__).with_name(name).read_bytes().replace(b"\r\n",b"\n")
        assert sha256(code).hexdigest()==h,name
    assert data["replay_error"]<1.e-6
    assert data["groups"]==dict(micro=7,long=54,middle=6,normal=46)
    assert data["groups"]==Counter(r["group"] for r in data["records"])
    for i,(r,t,row) in enumerate(zip(data["records"],diag["items"],dev_rows(),strict=True)):
        assert i==r["index"]==t["index"] and t["image"]==Path(row["image"]).name
        assert all(r[k]==t[k] for k in ("area","group","changed")),i
        if r["group"] in ("long","middle"):
            assert not r["changed"] and r["ap"]["long"]==r["ap"]["protected"],i
        if r["group"]=="micro":
            for key,value in zip(("long","protected"),t["preview_ap"],strict=True):
                assert abs(r["ap"][key]-value)<1.e-4,(i,key)
    for group,values in diag["fixed"]["ap"].items():
        for key,score in values.items():
            assert abs(score-data["summary"][group][key]["pixel_ap"])<1.e-4,(group,key)
    return data


def pct(v):
    return f"{100*v:.2f}%"


def build(diag):
    data = audit(diag)
    summary = data["summary"]
    cases = [(t,r["ap"]) for t,r in zip(diag["items"],data["records"],strict=True)
             if r["group"]=="micro"]
    old = summary["all"]["long"]
    new = summary["all"]["protected"]
    focus = summary["micro"]
    fixed = diag["fixed"]
    changed = Counter(r["group"] for r in data["records"] if r["changed"])
    n_long = sum(t["group"]=="long" and t["gated"] for t in diag["items"])
    better = sum(a["protected"]>a["long"] for _,a in cases)
    omission = [s["protected"] for s in fixed["omit"]]
    normal = fixed["by_group"]["normal"]
    assert len(cases)==7 and len(omission)==7
    page = [
        "# 陶瓷片短裂纹保护",
        "",
        f"113 张开发图的像素 AP 从 {pct(old['pixel_ap'])} 提到 {pct(new['pixel_ap'])}，"
        f"增加 {100*(new['pixel_ap']-old['pixel_ap']):.3f} 个百分点。"
        f"微小组从 {pct(focus['long']['pixel_ap'])} 提到 {pct(focus['protected']['pixel_ap'])}。"
        "54 张长裂纹和 6 张中间组的原尺寸热图均逐像素相同。",
        "",
        "这是看过样本并选过参数的开发集回放。只重跑陶瓷片，未读取 448 张保留图，未替换历史基准。"
        "共有 7 张微小裂纹图，合计只有 54 个标注像素，不能据此推断新样本效果。",
        "",
        "## 算法改动",
        "",
        "25 像素方向平均能突出连续的长线，也会稀释弯折的短线。"
        "本轮沿用原模型和整图分数，仅在检索结果为陶瓷片时处理定位热图。输入只有 RGB 和原热图，分组标签仅用于评测。",
        "",
        "1. 在 512 × 440 网格上计算原版方向热图 L。若峰值达到 0.075，原样返回。"
        "否则在三倍网格上做 13 像素黑帽变换，提取暗细线。",
        "2. 筛选长度 14～54 个三倍网格像素的细长连通区域，排除边缘阶跃和低对比区域。"
        "结合暗线强度和原模型响应得到支持度 S。没有足够支持时仍返回 L。",
        "3. 直接补分对照取 max(L, 0.10 × S)。保护版按细长度和对比度在 0.05～0.10 之间分配权重 w，"
        "取 max(0.70 × L, w × S)。有短线时会压低该图其他弱响应，弱长裂纹与短线共存时仍有风险。"
        "强长线保护也可能使同图的微小裂纹得不到补分。",
        "",
        "## 服务器原尺寸推理",
        "",
        "在评测网格上按图分组。标注 1～10 像素为微小组，其余含跨度至少 25 像素的八连通标注为长裂纹，"
        "其他异常图列入中间组。每组加入同一批 46 张正常图，再把组内所有像素合并排序。全部 113 张另算一次，每张只计一次。",
        "",
        "| 分组 | 方法 | 像素 AP | 最大 F1 | AUPRO | 70% 召回时误报像素 | 其中正常图 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for group,n in (("micro",7),("long",54),("middle",6),("all",113)):
        name = GROUPS[group]+(f" {n}+46" if group!="all" else " 113")
        for key in METHODS:
            s = summary[group][key]
            m = s["at70"]
            page.append(f"| {name} | {LABELS[key]} | {pct(s['pixel_ap'])} | {pct(s['pixel_f1'])} | "
                        f"{pct(s['pixel_aupro'])} | {m['fp']:,} | {m['normal_fp']:,} |")
    page += [
        "",
        f"长裂纹中 {n_long} 张因峰值直接保留，另 {54-n_long} 张未触发补分。"
        f"正常图有 {changed['normal']}/46 张热图变化，长裂纹组 AP 的细微变化来自共享的正常图。"
        f"整图 AP 仍为 {pct(data['whole']['image_ap'])}，整图 F1 为 {pct(data['whole']['image_f1'])}。",
        "",
        "## 逐图复核",
        "",
        "以下是单图内部像素 AP，不含其他图。后批中四张是上轮发现退步的样本。本轮两批都参与分析。",
        "",
        "| 图片 | 原批次 | 标注像素 | 原始热图 | 25 像素 | 直接补分 | 短尺度保护 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for t,scores in cases:
        phase = "首批" if t["phase"]=="pilot" else "后批"
        values = " | ".join(pct(scores[k]) for k in METHODS)
        page.append(f"| {t['image']} | {phase} | {t['area']} | {values} |")
    page += [
        "",
        f"相对 25 像素方案，{better}/7 张单图 AP 提升。用缓存每次去掉一张微小图，保留相同 46 张正常图，"
        f"其余 6 张的联合 AP 为 {pct(min(omission))}～{pct(max(omission))}。"
        "这仅检验个别样本对结果的影响，参数并未重新选择。",
        "",
        "## 沿用同一阈值",
        "",
        f"用上一版在全部 113 张图上达到 70% 像素召回率的阈值 {fixed['threshold']:.6f}，"
        "在本地缓存重建的两版热图上使用相同阈值。表中命中张数要求至少一个标注像素过线。"
        "服务器表中的误报数使用各组、各方法自身达到 70% 召回率的阈值。",
        "",
        "| 分组 | 标注像素 | 命中像素 | 命中张数 | 误报像素 |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in ("micro","long","middle","normal"):
        rec = fixed["by_group"][name]
        def diff(key):
            return f"{rec['long'][key]:,} → {rec['protected'][key]:,}"
        hits = diff("hits") if name!="normal" else "—"
        page.append(f"| {GROUPS[name]} | {rec['area']:,} | {diff('tp')} | {hits} | {diff('fp')} |")
    page += [
        "",
        f"正常图中新增 {normal['added_fp']} 个越线误报像素，另有 {normal['removed_fp']} 个回落。"
        f"至少有一个像素越线的正常图从 {normal['long']['fired']} 张变为 {normal['protected']['fired']} 张。"
        "这一代价需在新数据上复核，像素越线与整图评分分开统计。",
        "",
        "## 复现",
        "",
        "- 入口为 src/wht_tiles/shortcrack.py 的 predict。服务器在 stage6/wht_shortcrack_v1 下保留四个脚本和 ready 标记，"
        "从该目录用项目环境启动 run_shortcrack.py。依赖相邻历史模型及结构修正归档。"
        "对照模式共享模型输出，首图与热图变化的图另跑单输出入口，检查整图得分与原尺寸热图完全一致。",
        "- 将服务器 summary.json 放在本地 runs/stage6/wht_shortcrack_v1，保留上一轮的热图缓存和评测脚本。"
        "运行 python src/wht_tiles/report_shortcrack.py 检查版本、逐图分组、变化记录及两版分组 AP，并重建本报告和对照页。",
        "- 本机 runs/stage6/wht_shortcrack_v1/heatmaps.html 展示全部微小样本、方向峰值最弱的长裂纹和保护后峰值最高的已改动正常图。"
        "查看页包含原图像素，仅存本地。summary.json 为服务器原始记录，fixed.json 为缓存复核，micro_cases.csv 记录单图 AP 小数值。",
    ]
    REPORT.mkdir(parents=True,exist_ok=True)
    (REPORT/"summary.json").write_bytes((HERE/"summary.json").read_bytes())
    (REPORT/"fixed.json").write_text(json.dumps(fixed,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    (REPORT/"README.md").write_text("\n".join(page)+"\n",encoding="utf-8")
    with (REPORT/"micro_cases.csv").open("w",newline="",encoding="utf-8") as f:
        writer = csv.writer(f,lineterminator="\n")
        writer.writerow(["image","phase","area",*METHODS])
        for t,a in cases:
            writer.writerow([t["image"],t["phase"],t["area"],*(a[k] for k in METHODS)])
    print(page[2])


if __name__=="__main__":
    build(diagnostics())
