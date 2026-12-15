"""Create the per-category comparison from audited numbers with no image dependencies."""
from pathlib import Path
import csv
from html import escape
import json
import math

OUT = Path(__file__).resolve().parents[2]/"reports/wht-multi10"


def color(v):
    start = (246,249,251)
    end = (14,111,102) if v>0 else (172,64,40)
    mix = min(1,(abs(v)/2.5)**.65)
    rgb = tuple(round(x+(y-x)*mix) for x,y in zip(start,end))
    return ("#%02x%02x%02x"%rgb,"#ffffff" if mix>.69 else "#1c3043")


def draw(out=OUT, *, layers=False):
    table = {}
    with (out/"per_class.csv").open(encoding="utf8") as f:
        for row in csv.DictReader(f):
            table.setdefault(row["category"],{})[row["method"]] = row
    methods = json.loads((out/"summary.json").read_bytes())["methods"]
    assert len(table)==30
    best = max(list(methods)[1:],key=lambda m:methods[m]["pixel_ap_pct"])
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1350" height="1370" viewBox="0 0 1350 1370">',
           '<rect width="1350" height="1370" fill="white"/>',
           '<g font-family="Segoe UI, Microsoft YaHei, sans-serif" font-size="16">']

    def label(x,y,text,align="start",size=16,fill="#193347",weight=400):
        svg.append(f'<text x="{x}" y="{y}" text-anchor="{align}" font-size="{size}" '
                   f'font-weight="{weight}" fill="{fill}">{escape(str(text))}</text>')

    label(32,46,"分层匹配与自适应融合对像素定位的影响" if layers else "多参考匹配对像素定位的影响",size=30,weight=700)
    label(32,82,f"30 类开发集 · 1,760 张图　按候选中平均 AP 最高的 {best} 组的逐类 AP 变化排序",fill="#496378")
    label(32,115,"A 列为原版百分数，其余列为相对 A 的变化（百分点）。",size=17)
    label(1025,115,"■ 提升",fill="#0e6f66",weight=600)
    label(1140,115,"■ 下降",fill="#ac4028",weight=600)
    label(32,184,"类别",weight=600)
    label(245,184,"张数","middle",weight=600)
    for j,title in enumerate(("像素 AP","像素 F1")):
        x = 285+j*520
        label(x+249,152,title,"middle",19,weight=600)
        for k,m in enumerate(methods):
            label(x+41+k*84,184,m,"middle",weight=600)
    names = sorted(table,key=lambda c:float(table[c][best]["ap_gain_pp"]),reverse=True)
    for i,c in enumerate([None]+names):
        y = 194+35*i
        r = methods if c is None else table[c]
        weight = 700 if c is None else 400
        label(32,y+23,c or "30 类等权平均",size=15,weight=weight)
        label(245,y+23,1760 if c is None else r["A"]["n"],"middle",15,weight=weight)
        for j,key in enumerate(("ap","f1")):
            for k,m in enumerate(methods):
                x = 285+j*520+k*84
                val = float(r[m][key+"_gain_pp" if k else "pixel_"+key+"_pct"])
                assert math.isfinite(val)
                bg,fg = color(val) if k else ("#e0eaf1","#193347")
                text = ("0.00" if abs(val)<.005 else f"{val:+.2f}") if k else f"{val:.2f}"
                svg.append(f'<rect x="{x}" y="{y}" width="82" height="33" rx="3" fill="{bg}"/>')
                label(x+41,y+23,text,"middle",16,fg,weight)
    legend = ("B1 仅第 6 层　　B2 两路等权　　C1 两层距离一致时多融合　　C2 局部对比度自适应　　C3 仅在细尺度启用 C2"
              if layers else "B1 三参考均值　　B2 固定半权重　　C1 局部自适应　　C2 加整图门控　　C3 仅在局部与整图最佳参考相同时门控")
    label(32,1313,legend,size=16)
    label(32,1345,"色深在 ±2.5 个百分点处饱和。表格保留两位小数，统计涨跌使用原始精度。",size=15,fill="#496378")
    svg.append("</g></svg>")
    (out/"comparison.svg").write_text("\n".join(svg)+"\n",encoding="utf8")


if __name__=="__main__":
    draw()
