"""Display absolute baseline scores and AP changes from all paired development runs."""
from html import escape
from plot_multi10 import color
from report_density16 import OUT,RUN,read,METHODS,EXTRA


def draw():
    d = read(OUT/"summary.json")
    frozen = read(OUT/"frozen.json")
    records = read(RUN/"combined.json")["per_class"]
    methods = METHODS+EXTRA
    best = frozen["accuracy"]
    stable = frozen["conservative"]
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1340" height="1420" viewBox="0 0 1340 1420">',
           '<rect width="1340" height="1420" fill="#ffffff"/>',
           '<g font-family="Segoe UI, Microsoft YaHei, sans-serif" fill="#173448">']

    def text(x,y,label,size=16,anchor="middle",fg="#173448",bold=False):
        svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
                   f'font-weight="{700 if bold else 400}" fill="{fg}">{escape(str(label))}</text>')

    text(32,48,"正常外观分布与缺陷定位",30,"start",bold=True)
    text(1300,44,"30 类等权  /  1,760 张开发图",18,"end")
    for j,(title,m) in enumerate((("原统一版","base"),("最高 AP",best),("控制退步",stable))):
        text(32+432*j,93,f"{title}    {m}",17,"start",fg="#4b6777")
        text(32+432*j,132,f'像素 AP   {d["macro"][m]["pixel_ap"]*100:.3f}%',26,"start",bold=True)
    text(32,174,"原版列为像素 AP，其余各列为像素 AP 的变化（百分点）。绿色表示提高，橙色表示下降。",16,"start")
    text(32,222,"类别",16,"start",bold=True)
    text(236,222,"张数",bold=True)
    for i,m in enumerate(methods):
        text(318+104*i,222,"原版" if i==0 else m,15,bold=m in ("base",best,stable))
    names = sorted(records,key=lambda c:records[c]["metrics"][best]["pixel_ap"]-
                   records[c]["metrics"]["base"]["pixel_ap"],reverse=True)
    for j,c in enumerate([None]+names):
        y = 235+35*j
        table = records[c]["metrics"] if c else d["macro"]
        text(32,y+22,c or "30 类平均",15,"start",bold=not c)
        text(236,y+22,records[c]["n"] if c else 1760,15,bold=not c)
        for i,m in enumerate(methods):
            x = 318+i*104
            v = (table[m]["pixel_ap"]-(table["base"]["pixel_ap"] if i else 0))*100
            bg,fg = color(v) if i else ("#deebf1","#16334b")
            svg.append(f'<rect x="{x-50}" y="{y}" width="100" height="32" fill="{bg}" rx="3"/>')
            shown = ("0.00" if abs(v)<.005 else f"{v:+.2f}") if i else f"{v:.2f}%"
            text(x,y+22,shown,16,fg=fg,bold=not c)
    text(32,1357,"各类采用同一套参数，依据统一版检索结果调用对应的正常分布。每列单独评测。",16,"start")
    text(32,1388,"这里的开发图用于比较方法。历史 448 张保留图未参与本轮评测。",15,"start",fg="#4b6777")
    svg.append("</g></svg>")
    (OUT/"comparison.svg").write_text("\n".join(svg)+"\n",encoding="utf8")


if __name__=="__main__":
    draw()
