"""Summarize two independent paired runs. Input is the operators experiment directory."""
import csv,json,sys
from pathlib import Path
import numpy as np
root=Path(sys.argv[1])
out=Path(sys.argv[2])
out.mkdir(exist_ok=True,parents=True)
def rows(p):
    return [json.loads(x) for x in (root/p).read_text().splitlines()]
a=rows('development/pairs.jsonl')
comp=root/'comparison' if (root/'comparison').is_dir() else root
b=[json.loads(x) for x in (comp/'approx.jsonl').read_text().splitlines()]
d=json.loads((comp/'metrics.json').read_text())
assert len(d)==30 and len(a)==len(b)==len(set(x['path'] for x in a))==1760
assert sorted(x['path'] for x in a)==sorted(x['path'] for x in b)
assert all(x['score_delta']==x['delta']==0 and x['contours'] for x in a)
def timing(times):
    t=np.asarray(times)
    return [float(t.mean()),float(np.median(t)),float(np.percentile(t,95)),int(sum(t<=100))]
def fmt(x):
    return '|'.join(f'{v:.3f}' if isinstance(v,float) else str(v) for v in x)
lines=['# 推理算子全量验证','',
'同一重建模型，开发集 30 类 1760 张，RTX 6000 Ada 共享 GPU 5。已解码 RGB 到阈值 0.5 的轮廓，含 CUDA 同步，不含加载、预热、读写和评分。两轮负载不同，只在同轮内比较。每张每种模式计时一次。第一轮逐图交替顺序，第二轮轮换三种模式，均按类预热。','',
'|轮次|路径|均值 ms|中位数 ms|P95 ms|≤100 ms 张数|','|---|---|---:|---:|---:|---:|']
with (out/'分产品.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f)
    w.writerow(['category','n','round','mode','mean','median','p95','within100','pixel_ap','pixel_f1','image_ap','image_f1'])
    for cat in ['all',*d]:
        for j,data,modes in [(1,a,['base','exact']),(2,b,['base','triton','fp16'])]:
            g=[x for x in data if cat=='all' or x['path'].startswith(cat+'/')]
            for k in modes:
                t=timing([x[k] if j==1 else x[k][0] for x in g])
                if cat=='all':lines.append('|'+fmt([j,k,*t])+'|')
                else:w.writerow([cat,len(g),j,k,*t,*(d[cat][k] if j==2 else [])])
lines+=['','第一轮 exact 与上一版 fast（base）的整图分数、原尺寸热图和轮廓全部一致。第二轮每个实验均包含并行优化，分别增加 Triton 颜色归约或粗细尺度混合精度。两种近似模式未叠加。','',
'## 第二轮开发集自检','',
'热图长边 512、掩码最近邻，按产品等权的 AP 与最佳 F1，单位为 %。没有使用保留集或官方评分器。','',
'|模式|像素 AP|像素 F1|整图 AP|整图 F1|最大分数差|最大热图差|轮廓变化张数|','|---|---:|---:|---:|---:|---:|---:|---:|']
for k in ('base','triton','fp16'):
    metrics=np.mean([x[k] for x in d.values()],axis=0)*100
    _,s,h,p=np.array([x[k] for x in b]).T
    lines.append('|'+fmt([k,*metrics.tolist(),f'{max(s):.7g}',f'{max(h):.7g}',int(sum(p==0))])+'|')
for k in ('triton','fp16'):
    delta,cat=min(((r[k][0]-r['base'][0])*100,c) for c,r in d.items())
    lines+=['',f'{k} 像素 AP 降幅最大的类别为 {cat}，变化 {delta:+.4g} 个百分点。']
lines+=['','[逐类速度和精度](分产品.csv) · 第一轮输出已验证完全相同，故不重复评分。']
text='\n'.join(lines)+'\n'
(out/'全量结果.md').write_text(text)
print(text)
