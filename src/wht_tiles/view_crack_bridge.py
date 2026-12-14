"""Render the annotated target locally without placing image content in reports."""
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle
import numpy as np

from study_crack_bridge import HERE, CUTOFF, samples, native_grid, rgb, bridge_grid
from crack_bridge import connected_traces


def render():
    path, field, mask = next((p,f,m) for p,f,m in samples("holdout")
                               if p.endswith("/177.png") and m.any())
    image = rgb(path)
    gray = cv2.cvtColor(image,cv2.COLOR_RGB2GRAY)
    gray = cv2.resize(gray,(field.shape[1]*3,field.shape[0]*3),interpolation=cv2.INTER_AREA)
    lines = connected_traces(gray)
    old, _, new = bridge_grid(field,image,compare=True)
    before,after = [native_grid(v,image.shape[1::-1]) for v in (old,new)]
    y,x = np.rint(np.argwhere(mask).mean(axis=0)).astype(int)
    cut = np.s_[y-7:y+8,x-7:x+8]
    fine = np.s_[3*(y-7):3*(y+8),3*(x-7):3*(x+8)]
    font = FontProperties(fname="C:/Windows/Fonts/msyh.ttc")
    bold = FontProperties(fname="C:/Windows/Fonts/msyhbd.ttc")
    fig,axes = plt.subplots(1,4,figsize=(14,4.8),facecolor="#f6f8fa")
    fig.subplots_adjust(left=.025,right=.975,top=.82,bottom=.18,wspace=.065)
    fig.text(.025,.906,"陶瓷片 177.png   /   微小裂纹断点连接",color="#172e42",fontsize=18,fontproperties=bold)
    fig.text(.975,.91,f"固定阈值 {CUTOFF:.6f}   ·   标注 {int(mask.sum())} 个像素",ha="right",fontsize=11,
             color="#41566a",fontproperties=font)
    local = gray[fine].astype("f")
    detail = local - cv2.GaussianBlur(local,(0,0),4)
    axes[0].imshow(detail,cmap="gray",vmin=-7,vmax=6,interpolation="nearest")
    trace = lines[fine]
    panel = np.full((*trace.shape,3),[24,41,59],dtype=np.uint8)
    panel[trace>=6] = [104,206,229]
    panel[trace==5] = [251,169,57]
    axes[1].imshow(panel,interpolation="nearest")
    for ax,values in zip(axes[2:],(before,after)):
        ax.imshow(values[cut],cmap="inferno",vmin=0,vmax=.1,interpolation="nearest")
        for i,j in np.argwhere(mask[cut]):
            ax.add_patch(Rectangle((j-.5,i-.5),1,1,fill=False,edgecolor="#71f5ee",lw=1.2))
    titles = ["局部灰度差","双阈值连接","原短裂纹保护","连接并筛选后"]
    foot = ["细线的对比度已增强","蓝色为强响应，橙色为弱响应"]
    for data in (before,after):
        fire = data>=CUTOFF
        foot.append(f"命中 {int((fire&mask).sum())}/6    全图误报 {int((fire&~mask).sum())} 像素")
    for ax,title,note in zip(axes,titles,foot):
        ax.set_axis_off()
        ax.set_title(title,color="#1b354c",fontproperties=bold,fontsize=12,pad=9)
        ax.text(.5,-.096,note,ha="center",transform=ax.transAxes,color="#364e60",fontproperties=font,fontsize=10)
    fig.text(.025,.047,"四幅图展示相同范围。右侧两幅使用相同色尺（0 至 0.10），青色框标出真实裂纹像素。",
             color="#456075",fontsize=10,fontproperties=font)
    fig.savefig(HERE/"177.png",dpi=115)
    plt.close(fig)


if __name__=="__main__":
    render()
