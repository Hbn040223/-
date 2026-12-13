"""Offline inspection of aligned RGB, annotation, perturbation probability and scores."""
from base64 import b64encode
from collections import Counter
import json
from pathlib import Path

import cv2
import numpy as np

NAMES = {
    "infusion_bottle_bottom5": "输液瓶底",
    "ceramic_wafer": "陶瓷片",
    "air_conditioner_filter": "空调滤网",
}
SCORES = ("base", "old", "new")


def _encode(array):
    return b64encode(np.ascontiguousarray(array).tobytes()).decode("ascii")


def _anchor(scores, region):
    """Flat argmax constrained to the region. Empty masks are allowed."""
    if not region.any():
        return None
    y, x = np.unravel_index(np.where(region, scores, -np.inf).argmax(), scores.shape)
    return [int(x), int(y)]


def _describe(score, mask):
    inside, outside = score[mask], score[~mask]
    middle = float(np.median(inside)) if inside.size else None
    return {
        "middle": middle,
        "peak": float(outside.max()) if outside.size else None,
        "above": int((outside > middle).sum()) if inside.size and outside.size else None,
    }


def _pack(record):
    rgb = np.asarray(record["rgb"])
    mask = np.asarray(record["mask"], dtype=bool)
    if (mask.ndim != 2 or not mask.size or rgb.shape != (*mask.shape, 3)
            or rgb.dtype != np.uint8):
        raise ValueError("Expected aligned HxWx3 uint8 RGB and HxW mask")
    h, w = mask.shape
    fields = [np.asarray(record[key], dtype=np.float32) for key in (*SCORES, "prob")]
    for key, a in zip((*SCORES, "prob"), fields):
        if a.shape != mask.shape or not np.isfinite(a).all() or a.min() < -1e-6 or a.max() > 1.000001:
            raise ValueError(f"{key} must be a finite, aligned field in [0, 1]")
    base, old, new, prob = fields
    scale = max(float(a.max()) for a in (base, old, new)) or 1.
    # Statistics and point selection use the original scores. Only display layers
    # are packed as 16-bit integers, relative to the same image-level scale.
    layers = [_encode(np.rint(a.clip(0, cap) / cap * 65535).astype("<u2"))
              for a, cap in zip(fields, (scale, scale, scale, 1.))]
    target = _anchor(base-old, mask)
    zoom = 1.
    if target is not None:
        x, y = target
        _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype("u1"))
        width, height = stats[labels[y, x], 2:4]
        zoom = max(1., min(24., max(h, w) / max(22, 2.6 * max(width, height))))
    cat = str(record["category"])
    return dict(name=NAMES.get(cat, cat), image=str(record["image"]), w=w, h=h,
                rgb=_encode(rgb), mask=_encode(np.packbits(mask)), layers=layers,
                scale=scale, defect=target, peak=_anchor(old, ~mask), zoom=zoom,
                area=int(mask.sum()), rows=[_describe(a, mask) for a in fields[:3]])


def render(records, out):
    """Write a standalone HTML diagnostic. The output embeds the source pixels."""
    cases = [_pack(record) for record in records]
    if not cases:
        raise ValueError("No cases to display")
    counts = Counter(c["name"] for c in cases)
    index = Counter()
    for case in cases:
        name = case["name"]
        index[name] += 1
        case["title"] = f"{name} {index[name]}" if counts[name] > 1 else name
    data = json.dumps(cases, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_HTML.replace("__CASES__", data), encoding="utf-8")
    return path


_HTML = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>缺陷定位热图对照 · 启智杯</title>
<style>
:root{color-scheme:light;--ink:#122339;--dim:#536579;--line:#dbe3eb;--accent:#006c69;--mint:#49ffd2;--pink:#ff71bc}
*{box-sizing:border-box}
body{margin:0;background:#f2f5f8;color:var(--ink);font:14px/1.55 "Segoe UI","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1580px;padding:24px clamp(12px,3vw,44px);margin:auto}
header,nav,.row,.tools,.keys,.panel h3,.legend{display:flex;align-items:center;flex-wrap:wrap;gap:10px}
header,.row,.panel h3{justify-content:space-between}
.eyebrow{color:var(--accent);font-weight:700;letter-spacing:1.5px;font-size:12px}
h1,h2,h3,p{margin:0}h1{font-size:clamp(23px,2.5vw,31px);font-weight:700;letter-spacing:.5px}h2{font-size:16px}
small,.muted{font-size:12px;color:var(--dim);font-weight:400}
nav{gap:6px}
button{border-radius:8px;padding:7px 13px;font:inherit;color:var(--ink);cursor:pointer;background:#fff;border:1px solid var(--line)}
button:hover{background:#e6f6f3;border-color:#63bdb6}
button[aria-pressed=true]{background:var(--accent);border-color:var(--accent);color:#fff}
button:focus-visible,input:focus-visible{outline:3px solid #13887f;outline-offset:2px}
button:disabled{cursor:default;opacity:.45}
#file{font:12px/1.6 Consolas,monospace;color:var(--dim);overflow-wrap:anywhere;margin:10px 0 15px}
.tools{gap:6px}.controls{padding:11px 12px;margin-bottom:10px;border-radius:12px;background:#fff;border:1px solid var(--line)}
.controls button{font-size:13px;padding:5px 10px}
label{display:inline-flex;align-items:center;cursor:pointer;gap:4px;color:var(--dim);font-size:13px}
input{accent-color:var(--accent)}input[type=range]{width:106px}
#mag{width:47px;font:600 13px Consolas,monospace}
.keys{gap:14px;font-size:12px}
.keys span{display:inline-flex;align-items:center;gap:6px}
.dot,.diamond{display:inline-block;width:10px;height:10px;background:#128d7f;border:1px solid #075c55;border-radius:50%}
.diamond{background:#e74593;border-color:#bc236a;transform:rotate(45deg);border-radius:2px}
#grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:9px}
.panel{background:#fff;border:1px solid var(--line);border-radius:12px;overflow:hidden}
.panel h3{font-size:14px;padding:10px 12px;gap:4px}
.panel h3 b{font:600 13px Consolas,monospace}
#grid .panel:last-child{border-color:#69aaa5}
#grid .panel:last-child h3{color:var(--accent);background:#effaf8}
canvas{display:block;width:100%;aspect-ratio:1;background:#09111d;cursor:crosshair;touch-action:none}
canvas:active{cursor:grabbing}
.legend{font-size:12px;color:var(--dim);margin:12px 0 15px;gap:7px}
.legend i{display:inline-block;flex:1;min-width:60px;max-width:260px;height:9px;border-radius:4px}
#readout{color:var(--ink);margin-left:auto;font:13px Consolas,"Microsoft YaHei",sans-serif}
.lower{display:grid;grid-template-columns:1fr 1fr 3.1fr;gap:10px}
.stats{padding:14px 17px}
table{width:100%;border-collapse:collapse;font-size:13px;text-align:right;margin:7px 0}
td,th{padding:6px 3px;border-bottom:1px solid #e8edf2}
td:first-child,th:first-child{text-align:left}
th{font-size:12px;color:var(--dim);font-weight:500}
td{font-weight:600}
#note{color:var(--accent);font-weight:600;margin:9px 0 4px}
footer{margin-top:12px}
@media(max-width:980px){
 #grid,.lower{grid-template-columns:repeat(2,minmax(0,1fr))}
 .lower .stats{grid-column:span 2}
 .lower canvas{max-width:270px;margin:auto}
 #readout{margin-left:0}
}
@media(max-width:580px){
 .panel h3{font-size:12px;padding:7px}.panel h3 b{font-size:12px}
 button{padding:5px 8px;font-size:13px}.stats{padding:11px 8px}
 .keys{gap:9px}td,th{font-size:11px}main{padding:14px 9px}
}
</style>
</head>
<body>
<main>
<header>
<div><div class="eyebrow">启智杯 &nbsp; / &nbsp; 命题 1 &nbsp; · &nbsp; 开发集案例</div><h1>缺陷定位热图对照</h1></div>
<nav id="cases" aria-label="选择案例"></nav>
</header>
<p id="file"></p>
<div class="controls row">
<div class="tools">
<button id="fit">全图</button>
<button id="defect" title="标注内从基线到旧融合降分最多的位置">缺陷降分点</button>
<button id="peak" title="旧融合在标注区域外得分最高的位置">背景峰值</button>
<label>缩放 <input id="zoom" type="range" min="1" max="32" step=".1" value="1"></label><span id="mag"></span>
</div>
<div class="keys">
<span><i class="dot"></i> 缺陷降分点</span><span><i class="diamond"></i> 旧融合背景峰值</span>
<label><input type="checkbox" id="outline" checked>真值轮廓</label>
<label><input type="checkbox" id="marks" checked>定位标记</label>
</div>
</div>
<div id="grid">
<section class="panel"><h3>输入图像 <b id="where"></b></h3><canvas aria-label="输入图像"></canvas></section>
<section class="panel"><h3>基线 <b id="v0"></b></h3><canvas aria-label="基线热图"></canvas></section>
<section class="panel"><h3>旧融合 <b id="v1"></b></h3><canvas aria-label="旧融合热图"></canvas></section>
<section class="panel"><h3>优化后 <b id="v2"></b></h3><canvas aria-label="优化热图"></canvas></section>
</div>
<div class="legend">
<span>三张热图共用色尺</span><span>0</span><i id="bar"></i><span id="max"></span>
<label><input type="checkbox" id="shared">跨图统一</label>
<span id="readout"></span>
</div>
<div class="lower">
<section class="panel"><h3>原图定位 <small>点击跳转</small></h3><canvas aria-label="原图定位"></canvas></section>
<section class="panel"><h3>扰动概率 P <small>0 – 1</small></h3><canvas aria-label="扰动概率"></canvas></section>
<section class="panel stats">
<div class="row"><h2>背景像素排在缺陷前面的情况</h2><small id="area"></small></div>
<table><thead><tr><th>热图</th><th>缺陷中位分</th><th>背景最高分</th><th>超出中位分的背景像素</th></tr></thead><tbody id="table"></tbody></table>
<p id="note"></p><p class="muted">背景取当前图标注范围外的像素。最后一列统计分数严格高于本方法缺陷中位分的背景像素，越少越好。这里只比较单张图的排序，类别 AP 需在整组图上计算。</p>
</section>
</div>
<footer class="muted">拖动上方图像可同步平移，滚轮或滑块可缩放，双击恢复全图。青色轮廓为真实缺陷标注。缺陷降分点取标注内基线分数减旧融合分数最大的位置。图上读数按 16 位精度显示，表格由原始分数计算。</footer>
</main>
<script type="application/json" id="data">__CASES__</script>
<script>
"use strict";
const $ = id=>document.getElementById(id);
const cases = JSON.parse($("data").textContent);
$("data").remove();
const views = Array.from(document.querySelectorAll("canvas"));
const colors = ["#10152f","#34328a","#793c98","#c44470","#ee703e","#ffbc4d","#fff6bd"];
$("bar").style.background="linear-gradient(90deg,"+colors.join(",")+")";
const stops=colors.map(x=>x.slice(1).match(/../g).map(y=>parseInt(y,16)));
const lut=Array.from({length:1024},(_,i)=>{
  const t=i/1023*(stops.length-1), left=Math.min(Math.floor(t),stops.length-2);
  return stops[left].map((v,k)=>v+(stops[left+1][k]-v)*(t-left));
});
const clamp=(x,a,b)=>Math.max(a,Math.min(x,b));
const fmt=x=>x===null?"—":x.toFixed(5);
const count=x=>x===null?"—":x.toLocaleString("zh-CN");
const bytes=s=>Uint8Array.from(atob(s),v=>v.charCodeAt(0));
const allMax=Math.max(...cases.map(c=>c.scale));
let c, rgb, mask, scores, layers, shape, focus, cursor, zoom, active, drag;
function inside(i){return (mask[i>>3]>>(7-(i&7)))&1}
function boundary(){
  const path=new Path2D(), w=c.w, h=c.h;
  for(let i=0;i<w*h;i++) if(inside(i)){
    const x=i%w,y=Math.floor(i/w);
    if(!x||!inside(i-1)) {path.moveTo(x,y);path.lineTo(x,y+1)}
    if(x===w-1||!inside(i+1)) {path.moveTo(x+1,y);path.lineTo(x+1,y+1)}
    if(!y||!inside(i-w)) {path.moveTo(x,y);path.lineTo(x+1,y)}
    if(y===h-1||!inside(i+w)) {path.moveTo(x,y+1);path.lineTo(x+1,y+1)}
  }
  return path;
}
function makeLayers(){
  const cap=$("shared").checked?allMax:c.scale;
  $("max").textContent=fmt(cap);
  layers=[null,...scores].map((values,k)=>{
    const cv=document.createElement("canvas");
    cv.width=c.w;cv.height=c.h;
    const ctx=cv.getContext("2d"), img=ctx.createImageData(c.w,c.h), a=img.data;
    const scale=1023/65535*(k===4?1:c.scale/cap);
    for(let i=0,j=0;i<c.w*c.h;i++,j+=4){
      if(values){
        const color=lut[Math.round(values[i]*scale)];
        a[j]=color[0];a[j+1]=color[1];a[j+2]=color[2];
      }else{
        a[j]=rgb[i*3]; a[j+1]=rgb[i*3+1]; a[j+2]=rgb[i*3+2];
      }
      a[j+3]=255;
    }
    ctx.putImageData(img,0,0);
    return cv;
  });
}
function table(){
  $("area").textContent="标注 "+count(c.area)+" 像素 · "+(100*c.area/(c.w*c.h)).toFixed(3)+"%";
  $("table").replaceChildren();
  c.rows.forEach((r,k)=>{
    const tr=document.createElement("tr");
    for(const label of [["基线","旧融合","优化后"][k],fmt(r.middle),fmt(r.peak),count(r.above)]){
      const td=document.createElement("td");td.textContent=label;tr.append(td);
    }
    $("table").append(tr);
  });
  const [a,b,d]=c.rows.map(r=>r.above);
  const change=v=>v===0?"持平":(v>0?"增加 ":"减少 ")+count(Math.abs(v))+" 个";
  $("note").textContent=a===null?"当前图缺少可比较的标注或背景。":
    "高分背景像素从基线到旧融合"+change(b-a)+"，从旧融合到优化后"+change(d-b)+"。";
}
function camera(i){
  const edge=Math.max(c.w,c.h)/(i>=4?1:zoom);
  const coord=(v,len)=>edge>=len?(len-edge)/2:clamp(v-edge/2,0,len-edge);
  return {x:coord(focus[0],c.w),y:coord(focus[1],c.h),edge};
}
function paint(cv,i){
  const size=cv.clientWidth;
  if(!size)return;
  const px=Math.round(size*Math.min(2,window.devicePixelRatio||1));
  if(cv.width!==px||cv.height!==px)cv.width=cv.height=px;
  const ctx=cv.getContext("2d"), box=camera(i), s=size/box.edge;
  const X=x=>(x-box.x)*s, Y=y=>(y-box.y)*s;
  ctx.setTransform(px/size,0,0,px/size,0,0);
  ctx.clearRect(0,0,size,size);
  ctx.imageSmoothingEnabled=s<2;
  ctx.drawImage(layers[[0,1,2,3,0,4][i]],X(0),Y(0),c.w*s,c.h*s);
  function stroke(path,col,unit=1){
    ctx.strokeStyle="#06101cd9";ctx.lineWidth=3/unit;ctx.stroke(path);
    ctx.strokeStyle=col;ctx.lineWidth=1.5/unit;ctx.stroke(path);
  }
  if($("outline").checked){
    ctx.save();ctx.translate(X(0),Y(0));ctx.scale(s,s);
    stroke(shape,"#49ffd2",s);ctx.restore();
  }
  if(i>=4&&zoom>1){
    const box=camera(0), p=new Path2D();
    p.rect(X(box.x),Y(box.y),s*box.edge,s*box.edge);stroke(p,"#fff");
  }
  if($("marks").checked){
    if(c.defect){
      const p=new Path2D();
      p.arc(X(c.defect[0]+.5),Y(c.defect[1]+.5),6,0,2*Math.PI);
      stroke(p,"#49ffd2");
    }
    if(c.peak){
      const x=X(c.peak[0]+.5),y=Y(c.peak[1]+.5), p=new Path2D();
      p.moveTo(x-7,y);p.lineTo(x,y-7);p.lineTo(x+7,y);p.lineTo(x,y+7);p.closePath();
      stroke(p,"#ff71bc");
    }
  }
  if(cursor){
    const x=X(cursor[0]+.5), y=Y(cursor[1]+.5),p=new Path2D();
    for(const t of [-1,1]){
      p.moveTo(x+t*9,y);p.lineTo(x+t*18,y);p.moveTo(x,y+t*9);p.lineTo(x,y+t*18);
    }
    stroke(p,"#fff");
  }
}
let pending=false;
function show(){
  if(pending)return;
  pending=true;
  requestAnimationFrame(()=>{
    pending=false;
    views.forEach(paint);
    $("mag").textContent=zoom.toFixed(1)+"×";$("zoom").value=zoom;
    const j=cursor?cursor[1]*c.w+cursor[0]:-1;
    $("where").textContent=j<0?"":inside(j)?"标注内":"背景";
    for(let k=0;k<3;k++)$("v"+k).textContent=j<0?"":fmt(scores[k][j]*c.scale/65535);
    $("readout").textContent=j<0?"移入图像查看同一像素的分数":
      "x "+cursor[0]+"  y "+cursor[1]+"  ·  扰动概率 "+fmt(scores[3][j]/65535);
  });
}
function locate(point,level){
  zoom=clamp(level,1,32);
  cursor=point;
  focus=point?point.map(v=>v+.5):[c.w/2,c.h/2];
  show();
}
function select(i){
  active=i;c=cases[i];drag=null;
  Array.from($("cases").children).forEach((el,k)=>el.setAttribute("aria-pressed",k===active));
  $("file").textContent=c.image+"   ·   "+c.w+" × "+c.h;
  $("defect").disabled=!c.defect;$("peak").disabled=!c.peak;
  rgb=bytes(c.rgb);mask=bytes(c.mask);scores=c.layers.map(v=>new Uint16Array(bytes(v).buffer));
  shape=boundary();makeLayers();table();locate(c.defect||c.peak,1);
}
function unit(cv,event){
  const r=cv.getBoundingClientRect();
  return [(event.clientX-r.left)/r.width,(event.clientY-r.top)/r.height];
}
function point(cv,i,event){
  const p=unit(cv,event),b=camera(i);
  const x=Math.floor(b.x+b.edge*p[0]),y=Math.floor(b.y+b.edge*p[1]);
  return x>=0&&y>=0&&x<c.w&&y<c.h?[x,y]:null;
}
views.forEach((cv,i)=>{
  cv.onpointerdown=e=>{
    const pos=point(cv,i,e);if(!pos)return;
    if(i>=4){locate(pos,Math.max(zoom,3));return}
    cv.setPointerCapture(e.pointerId);
    const b=camera(i);
    drag={cv,p:unit(cv,e),x:b.x+b.edge/2,y:b.y+b.edge/2,edge:b.edge};cursor=pos;show();
  };
  cv.onpointermove=e=>{
    if(drag&&drag.cv===cv){
      const p=unit(cv,e);
      focus=[drag.x+(drag.p[0]-p[0])*drag.edge,drag.y+(drag.p[1]-p[1])*drag.edge];
    }
    cursor=point(cv,i,e);show();
  };
  cv.onlostpointercapture=()=>drag=null;
  if(i<4){
    cv.ondblclick=()=>locate(null,1);
    cv.addEventListener("wheel",e=>{
      const pos=point(cv,i,e);if(!pos)return;
      e.preventDefault();
      const u=unit(cv,e),b=camera(i);
      zoom=clamp(zoom*(e.deltaY<0?1.25:.8),1,32);
      const next=camera(i).edge;
      focus=[b.x+u[0]*(b.edge-next)+next/2,b.y+u[1]*(b.edge-next)+next/2];
      cursor=point(cv,i,e);show();
    },{passive:false});
  }
});
cases.forEach((item,k)=>{
  const b=document.createElement("button");b.textContent=item.title;b.onclick=()=>select(k);$("cases").append(b);
});
$("fit").onclick=()=>locate(null,1);
$("defect").onclick=()=>locate(c.defect,Math.max(2,c.zoom));
$("peak").onclick=()=>locate(c.peak,Math.min(16,Math.max(4,c.zoom)));
$("zoom").oninput=e=>{zoom=Number(e.target.value);show()};
$("shared").onchange=()=>{makeLayers();show()};
$("outline").onchange=show;$("marks").onchange=show;
window.onresize=show;
select(0);
</script>
</body>
</html>
"""
