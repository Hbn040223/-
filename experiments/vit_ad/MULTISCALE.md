# DINOv2 ViT-S/14 多尺度缺陷定位

在固定开发集上，最终版的像素 AP 达到 **50.54%**，按平台的五项公式加权为 **0.7091**。使用一个冻结的 ViT 处理全部 30 类产品。模型输出每张图的异常分数和原尺寸热图。

## 固定开发集对照

下面每列都使用同一份 1,760 张清单，先按产品独立评分，再对 30 类等权平均。2,252 张正常训练图用于建立参照库。候选设置在开发图上筛选，448 张保留图未用于拟合、调参或评测。这些是本地开发成绩，官方名次和隐藏测试集表现仍未知。

| 指标 | 原版 512 个中心 | 单尺度局部匹配 | 双尺度与颜色校正 | 最终版含平滑表面校正 |
| --- | ---: | ---: | ---: | ---: |
| 像素 AP | 0.2237 | 0.3975 | 0.4920 | 0.5054 |
| 像素 F1-max | 0.3023 | 0.4461 | 0.5051 | 0.5184 |
| 像素 AUPRO | 0.7094 | 0.8423 | 0.8731 | 0.8738 |
| 整图 AP | 0.9202 | 0.9522 | 0.9535 | 0.9535 |
| 整图 F1-max | 0.8946 | 0.9196 | 0.9245 | 0.9245 |
| 五项加权 | 0.5486 | 0.6573 | 0.7021 | 0.7091 |

平台加权公式为 `(13 × 像素 AP + 13 × 像素 F1 + 9 × 整图 AP + 9 × 整图 F1 + 6 × 像素 AUPRO) / 50`。与原版相比，最终版在 30 个产品上提高了像素 AP。陶瓷片从双尺度的 2.38% 提升到 42.73%。相对单尺度，电容仍从 30.13% 降到 15.92%，铭牌的最终像素 AP 也只有 15.66%。

## 拟合和推理

1. 使用公开的通用 DINOv2 ViT-S/14 权重并冻结编码器。低分辨率输入约有 32 × 32 个 14 像素的图块，高分辨率约有 52 × 52 个。两者均按图像宽高比调整网格，极端比例限制在 1∶4 至 4∶1。
2. 对全部正常训练图提取特征。从每种产品中最多选 24 张外观差异较大的正常图，共 664 张。在这批图的第 9、12 层图块特征上拟合两个 PCA 投影，分别保留 256 和 384 维。同时保存这些正常图的长边 512 像素 RGB 模板。训练目录名只用于均衡各产品的参照数量。
3. 推理时用输入图像第 6、9、12 层的特征从共享库检索 12 张正常图。在两个尺度上，逐图块比较特征相似度和归一化坐标距离。取两张异常图对应分数的几何平均。用最近的 6 张正常 RGB 模板估计颜色波动，在颜色偏差超过正常波动的区域提高定位分数。整图打分综合两个尺度的局部最高分区域和整图特征距离。
4. 对极平滑的产品表面，进一步利用局部色差定位细痕。开关取决于最近 6 张**正常参照图**中心区域的灰度标准差，平均低于 8 个灰度级才启用。固定开发清单中触发的为 113 张陶瓷片。其余 29 类的五项指标最大绝对变化为 0。产品名、标签、掩码和同批测试图都不进入预测函数。推理过程不更新参数或参照库。

在单尺度和双尺度选择阶段，曾使用固定开发清单中的 757 张图快速比较候选设置。平滑表面校正在其中的 30 张陶瓷片上筛选，再用最终检查点对完整的 1,760 张原图逐张推理。全量报告复用原版的长边 512 缩放和 PRO 积分规则。另用未经修改的原版离线评分器复核电容 87 张、输液瓶底 34 张和陶瓷片 113 张，234/234 张匹配，五项指标与全量评分最大绝对差为 2.2e-16。

## 复现

从仓库根目录运行。将 `DATA`、`WEIGHTS`、`OFFICIAL` 分别指向公开数据根目录、Meta 官方 DINOv2 ViT-S/14 权重及包含 `eval_offline.py` 和 `metrics.py` 的目录。默认路径与仓库约定一致。安装适合本机的 PyTorch 后，再安装实验依赖。

```bash
EXP=experiments/vit_ad
DATA=Omni-AD-30-release
WEIGHTS=pretrained/dinov2_vits14_pretrain.pth
OFFICIAL=赛事资料/官方离线评测脚本
OUT=runs/multiscale_refined
python -m pip install -r "$EXP/requirements.txt"
python "$EXP/vit_ad.py" fit --backbone dinov2_small --method multiscale --weights "$WEIGHTS" --data "$DATA" --model "$OUT/model.pt" --device cuda
python "$EXP/vit_ad.py" predict --model "$OUT/model.pt" --image "$DATA/ceramic_wafer/test/裂痕/002.png" --map "$OUT/example.npy" --device cuda
python "$EXP/evaluate_full.py" --model "$OUT/model.pt" --data "$DATA" --official-dir "$OFFICIAL" --out "$OUT/development" --device cuda
python "$EXP/evaluate_dev.py" --model "$OUT/model.pt" --data "$DATA" --official "$OFFICIAL/eval_offline.py" --category ceramic_wafer --out "$OUT/ceramic_wafer_official.json" --device cuda
python -m unittest discover -s "$EXP" -p 'test_local_match.py' -v
```

已有检查点时可直接从 `predict` 开始。训练、预测热图和评测均需要新的输出文件或目录。使用 `--method local` 可复现单尺度对照，`--method multiscale-base` 可复现不带平滑表面校正的双尺度对照。`--method centers` 保留了原版 512 个中心的方法。已训练检查点可在 CPU 和 CUDA 上预测。本文复核使用 PyTorch 2.10.0+cu126 和 OpenCV 4.5.4。其他硬件或库版本可能产生细微的浮点差异。

## 验证边界与文件

最终检查点约 2.08 GiB。两个尺度共用同一次正常数据拟合，未微调 ViT 权重。本机 GTX 1660 SUPER 上，拟合约 177 秒（不含读取通用预训练权重）。训练数据、参照模板与模型检查点未纳入 Git。

本轮优先优化精度。GTX 1660 SUPER 在全量评测时，从读取 PNG 到恢复原图热图的中位耗时为 218.5 ms，尚未满足 100 ms 单张要求。此项计时不含轮廓和写盘，最终版没有单独测量完整平台流程与显存峰值。原仓库 Docker 入口仍是 ResNet 基线，未将本实验证实为可提交镜像。

[单尺度逐类结果](results/local_match_summary.json) · [双尺度逐类结果](results/multiscale_summary.json) · [最终版逐类结果](results/multiscale_refined_summary.json) · [原版评分复核、检查点与数据摘要](results/multiscale_validation.json)

<details>
<summary>查看全部 30 类的像素 AP</summary>

| 产品 | 原版 | 单尺度 | 双尺度 | 最终版 |
| --- | ---: | ---: | ---: | ---: |
| air_conditioner_filter | 0.3689 | 0.5350 | 0.4764 | 0.4764 |
| battery_piece | 0.2513 | 0.6044 | 0.7963 | 0.7963 |
| battery_tab2 | 0.4216 | 0.4647 | 0.5838 | 0.5838 |
| button1 | 0.5631 | 0.8142 | 0.8546 | 0.8546 |
| capacitor1 | 0.0156 | 0.3013 | 0.1592 | 0.1592 |
| capacitor3 | 0.2452 | 0.5826 | 0.7751 | 0.7751 |
| ceramic_wafer | 0.0416 | 0.0344 | 0.0238 | 0.4273 |
| character_string | 0.6556 | 0.8237 | 0.8717 | 0.8717 |
| chip1 | 0.2816 | 0.3100 | 0.3747 | 0.3747 |
| cloth3 | 0.3527 | 0.5975 | 0.6468 | 0.6468 |
| coffee_cup_lid1 | 0.0630 | 0.5640 | 0.8736 | 0.8736 |
| dumplings2 | 0.3050 | 0.4542 | 0.4375 | 0.4375 |
| ice_cream_stick | 0.2273 | 0.4251 | 0.5889 | 0.5889 |
| infusion_bottle_bottom5 | 0.0786 | 0.2559 | 0.3489 | 0.3489 |
| infusion_pipe_interface2 | 0.1443 | 0.3392 | 0.3322 | 0.3322 |
| iron_lattice | 0.1025 | 0.2036 | 0.3444 | 0.3444 |
| led | 0.1782 | 0.2313 | 0.2697 | 0.2697 |
| lunch_box_lid | 0.1264 | 0.3268 | 0.3927 | 0.3927 |
| nameplate7 | 0.0145 | 0.0748 | 0.1566 | 0.1566 |
| remote_control | 0.0946 | 0.2713 | 0.5807 | 0.5807 |
| resistance13 | 0.1215 | 0.2306 | 0.4635 | 0.4635 |
| screw_thread | 0.1898 | 0.3808 | 0.3927 | 0.3927 |
| silicon_piece1 | 0.3382 | 0.4811 | 0.5312 | 0.5312 |
| solar_panel | 0.4559 | 0.4986 | 0.5869 | 0.5869 |
| spindle_top | 0.0740 | 0.1239 | 0.1938 | 0.1938 |
| wafer2 | 0.0756 | 0.1840 | 0.2914 | 0.2914 |
| webbing | 0.2138 | 0.6965 | 0.8689 | 0.8689 |
| work_piece12 | 0.1815 | 0.2912 | 0.5439 | 0.5439 |
| work_piece14 | 0.3803 | 0.4300 | 0.4576 | 0.4576 |
| work_piece7 | 0.1500 | 0.3941 | 0.5423 | 0.5423 |

</details>
