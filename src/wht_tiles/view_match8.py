import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from heatmap_analysis import RUN, SPLIT, DATA, read, ev, rgb
from match8_local import variants
import numpy as np
import cv2

HERE = RUN.parent/"wht_match8_v1"
CASES = [41,48,49,54,59,5,9,12,22,34,35]


def render():
    manifest = read(HERE/"manifest.json")
    rows = {r["image"]:r for r in read(SPLIT)["development"]}
    cn = FontProperties(fname="C:/Windows/Fonts/msyh.ttc")
    labels = {"wafer2":"晶圆","chip1":"芯片","iron_lattice":"铁网"}
    for cat,title in labels.items():
        examples = [i for i in CASES if rows[manifest["paths"][i]]["category"]==cat]
        row_height = 1.67 if cat=="iron_lattice" else 2.65
        page_height = row_height*len(examples)+1.2
        fig,axes = plt.subplots(len(examples),5,figsize=(14,page_height),facecolor="#fafbfc")
        fig.subplots_adjust(top=1-.98/page_height,bottom=.04,left=.082,right=.99,wspace=.06,hspace=.12)
        fig.text(.025,.964,title+"  /  局部特征匹配",fontproperties=cn,fontsize=15,color="#173248")
        fig.text(.98,.965,"青色轮廓为标注，单行共用色尺，亮色为高异常分数",ha="right",fontproperties=cn,fontsize=10)
        last = "三参考 + 背景 + 暗点" if cat=="wafer2" else "三参考 + 行列背景"
        for ax,name in zip(axes[0],("输入与标注","基线","同图匹配","三参考平均",last)):
            ax.set_title(name,fontproperties=cn,fontsize=11)
        for row_axes,i in zip(axes,examples):
            row = rows[manifest["paths"][i]]
            with np.load(HERE/f"{i:03d}.npz") as data:
                fields = [data[k] for k in ("baseline","self8","robust")]
            shape = fields[0].shape
            original = rgb(row["image"])
            local = dict(variants(cat,fields[0],fields[-1],original))
            native = cv2.resize(local["joint" if cat=="wafer2" else "axial"], original.shape[1::-1])
            fields.append(ev._resize_amap(native,*shape))
            image = cv2.resize(original,shape[::-1],interpolation=cv2.INTER_AREA)
            mask = np.zeros(shape,bool)
            if row["label"]:
                mask = ev._resize_mask(ev.load_gt_mask(str(DATA/row["mask"])),*shape)
            cap = max(m.max() for m in fields)
            row_axes[0].text(-.05,.5,row["defect"]+"\n"+row["image"].split("/")[-1],
                             transform=row_axes[0].transAxes,ha="right",va="center",fontproperties=cn,fontsize=9)
            for ax,field in zip(row_axes,[image]+fields):
                ax.imshow(field,cmap="inferno",vmin=0,vmax=cap)
                if mask.any():
                    ax.contour(mask,levels=[.5],colors=["#3bf2ed"],linewidths=.8)
                ax.set_axis_off()
        fig.savefig(HERE/(cat+".png"),dpi=102)
        plt.close(fig)


if __name__=="__main__":
    render()
