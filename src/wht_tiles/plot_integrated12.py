"""Show all classes in a paired replay and the four AP gains."""
from html import escape
from report_integrated12 import OUT,LABELS,read


def draw(out=OUT):
    d = read(out/"summary.json")
    holdout = d["config"].get("partition")=="holdout"
    records = d["per_class"]
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1150" height="1480" viewBox="0 0 1150 1480">',
           '<rect width="1150" height="1480" fill="white"/>',
           '<g font-family="Segoe UI, Microsoft YaHei, sans-serif" fill="#173145">']

    def text(x,y,label,size=16,color="#173145",align="start",bold=False):
        svg.append(f'<text x="{x}" y="{y}" font-weight="{700 if bold else 400}" fill="{color}" '
                   f'text-anchor="{align}" font-size="{size}">{escape(str(label))}</text>')

    def bar(x,y,w,h,color):
        svg.append(f'<rect x="{x}" y="{y}" width="{w:.3f}" height="{h}" rx="2" fill="{color}"/>')

    green = "#007b68"
    text(36,48,"历史保留图复测  /  像素定位" if holdout else "统一入口复测  /  像素定位",31,bold=True)
    sample = "保留图" if holdout else "开发图"
    text(1110,46,f'{d["categories"]} 类   ·   {d["samples"]:,} 张{sample}   ·   各类别等权',17,"#4f6778","end")
    for j,(k,title) in enumerate((("pixel_ap","像素 AP"),("pixel_f1","像素 F1"),("pixel_aupro","AUPRO"))):
        x = 36+j*366
        bar(x,72,345,109,"#eef5f8")
        a,b = [100*d["macro"][m][k] for m in ("original","integrated")]
        text(x+16,102,title,17,bold=True)
        text(x+16,153,f"{b:.3f}%",31,bold=True)
        text(x+328,150,f"{b-a:+.3f} 个百分点",15,green if b>=a else "#b64c12","end",True)
    text(36,226,"各类别按统一入口像素 AP 从低到高排列",19,bold=True)
    bar(686,213,24,11,"#88a9bd")
    text(720,225,"原版 AP",15)
    bar(826,213,24,11,green)
    text(860,225,"新增 AP",15)
    text(1110,225,"变化量为百分点",15,"#4f6778","end")
    for x,label in ((36,"类别"),(270,"张数"),(742,"像素 AP"),(827,"AP 变化"),(924,"像素 F1"),(1012,"F1 变化"),(1110,"AUPRO")):
        text(x,270,label,15,"#52697a","start" if x==36 else "end",True)
    for n in (0,25,50,75,100):
        text(303+n*3.42,270,n,13,"#52697a","middle")
    for i,(c,r) in enumerate(sorted(records.items(),key=lambda p:p[1]["metrics"]["integrated"]["pixel_ap"])):
        y = 301+i*37
        marked = c in LABELS
        if marked or i%2==0:
            bar(27,y-23,1095,34,"#e9f7f2" if marked else "#f6f8fa")
        a,b = [r["metrics"][m] for m in ("original","integrated")]
        text(36,y,LABELS.get(c,c),16,green if marked else "#173145",bold=marked)
        text(270,y,r["n"],15,"#52697a","end")
        bar(303,y-12,342,10,"#dce6eb")
        bar(303,y-12,342*a["pixel_ap"],10,"#88a9bd")
        if b["pixel_ap"]>a["pixel_ap"]:
            bar(303+342*a["pixel_ap"],y-12,342*(b["pixel_ap"]-a["pixel_ap"]),10,green)
        elif b["pixel_ap"]<a["pixel_ap"]:
            bar(303+342*b["pixel_ap"],y-12,342*(a["pixel_ap"]-b["pixel_ap"]),10,"#b64c12")
        for x,k in ((742,"pixel_ap"),(924,"pixel_f1"),(1110,"pixel_aupro")):
            text(x,y,f"{b[k]*100:.2f}%",16,"#173145","end",marked)
        for x,k in ((827,"pixel_ap"),(1012,"pixel_f1")):
            gain = r["delta_pp"][k]
            color = green if gain>=0 else "#b64c12"
            text(x,y,f"{gain:+.2f}" if marked else "—",16,color if marked else "#8fa4b0","end",marked)
    text(36,1427,f"绿色行表示启用了专项处理。其余 {len(records)-len(LABELS)} 类的原尺寸热图保持一致。",16)
    note = "历史保留图已用于多轮评估。" if holdout else "同一批开发图用于算法设计和复测。"
    text(36,1455,note+"表中数据不能代表隐藏测试集成绩。",15,"#52697a")
    svg.append("</g></svg>")
    (out/"comparison.svg").write_text("\n".join(svg)+"\n",encoding="utf8")


if __name__=="__main__":
    draw()
