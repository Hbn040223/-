# DINOv2 ViT-S/14 在 Omni-AD-30 上的实测

最新的精度优先版本见[多尺度实验与复现方法](MULTISCALE.md)。以下保留最初的共享中心模型，便于同一开发集上的对照。

## 原版共享中心模型

使用 Meta 的 [DINOv2 通用视觉预训练权重](https://github.com/facebookresearch/dinov2)，在 2,252 张正常训练图上拟合一个共享特征库。整套模型处理 30 类，推理只需图像。拟合特征库在 i7-12700、CPU 4 线程上用时 153 秒。输入长边 256，保持比例并补齐至 14 的倍数。使用完整 12 层编码器，融合第 6 和第 12 层特征。原 DeiT 使用前 6 层、取第 3 和第 6 层特征。两者的 512 个共享中心、训练采样策略、余弦距离打分和整图取最高 1% 均值均相同。各自用自己的训练特征重新拟合中心。

## 开发集成绩

用原团队的开发清单，共 1,760 张。每类独立计算指标，再对 30 类等权平均。448 张保留图未用于本实验。ResNet 的 256 单层结果摘自[团队分支记录](https://github.com/Hbn040223/-/blob/55ac9d7733e32389c25dbb5daaf4723b485f1270/README.md)，按产品拟合；两种 ViT 均为本机实测。

| 指标 | ResNet-18 | DeiT-Tiny | DINOv2 ViT-S/14 |
| --- | ---: | ---: | ---: |
| 像素 AP | 0.2000 | 0.1521 | 0.2237 |
| 像素 F1-max | 0.2751 | 0.2290 | 0.3023 |
| 像素 AUPRO | 0.7792 | 0.5657 | 0.7094 |
| 整图 AP | 0.9226 | 0.8622 | 0.9202 |
| 整图 F1-max | 0.8922 | 0.8445 | 0.8946 |
| 本地按平台五项权重加权 | 0.5437 | 0.4742 | 0.5486 |

加权方式为 (13 × 像素 AP + 13 × 像素 F1 + 6 × 像素 AUPRO + 9 × 整图 AP + 9 × 整图 F1) / 50。区域赛算法性能的名次归一化得分依赖其他队伍，表中数值只反映公开开发集。DINOv2 相对 DeiT 在 24 类提高了像素 AP，25 类提高了像素 F1。输液瓶底的像素 AP/F1 为 0.0786/0.2117，电容为 0.0156/0.0302。

全量评测复用原版脚本的掩码与热图缩放约定（长边 512）和 PRO 积分函数，用排序统计加速像素 PR 和 200 个阈值的区域召回计算。另用未经修改的原版离线评分器复核电容和输液瓶底两类，共匹配 121/121 张。两种 ViT 的五项指标与加速版最大绝对差均小于 1e-12。

## 本机 GPU 测速

GTX 1660 SUPER（6 GiB），PyTorch 2.10.0+cu126，单张 FP32，3 次合成图预热。逐张解码 PNG、预处理、模型前向、原图热图回传与校验、产生平台格式的多边形，显式同步 GPU。轮廓阈值由正常训练图的热图第 99 百分位估得 0.16944，1,335 张开发图有非空轮廓。计时不含加载检查点、预热、JSON 编码、写盘。GPU 与 CPU 的 1,760 个整图分数最大绝对差小于 0.000002。

| 平均 | 中位数 | P95 | 最慢 | 超过 100 ms |
| ---: | ---: | ---: | ---: | ---: |
| 49.7 ms | 27.6 ms | 244.7 ms | 267.4 ms | 176 / 1,760 |

超时集中在陶瓷片 113 张、遥控器 54 张、布料 7 张、螺纹 2 张。在这 176 张内，光是解码 PNG 并转为 RGB 的中位数就达到 193.6 ms。PyTorch 分配峰值 128.8 MiB、预留峰值 170.0 MiB，这两项仅统计 PyTorch CUDA 分配器。赛事服务器的整进程显存、端到端耗时和镜像接入仍需平台验证。

## 从仓库根目录复跑

准备 Python 3.10 或 3.11、与机器匹配的 PyTorch、比赛发布的数据与离线评测工具。下面按仓库约定将这些文件放在 `Omni-AD-30-release/`、`赛事资料/官方离线评测脚本/` 和 `pretrained/`。程序检查预训练文件的 SHA-256，再用正常图拟合一个可独立预测的检查点。每次运行请选择新的输出文件或目录。

```bash
EXP=experiments/vit_ad
DATA=Omni-AD-30-release
OUT=runs/dinov2
mkdir -p pretrained "$OUT"
python -m pip install -r "$EXP/requirements.txt"
curl -fL -o pretrained/dinov2_vits14_pretrain.pth https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth
python "$EXP/vit_ad.py" fit --backbone dinov2_small --weights pretrained/dinov2_vits14_pretrain.pth --data "$DATA" --model "$OUT/model.pt"
python "$EXP/vit_ad.py" predict --model "$OUT/model.pt" --image "$DATA/infusion_bottle_bottom5/train/good/000.png" --map "$OUT/example.npy"
python "$EXP/evaluate_full.py" --model "$OUT/model.pt" --data "$DATA" --out "$OUT/development"
python "$EXP/evaluate_dev.py" --model "$OUT/model.pt" --data "$DATA" --category capacitor1 --out "$OUT/capacitor1_official.json"
```

GPU 单张计时使用 OpenCV 提取轮廓。本次为 4.5.4，在新环境中也可使用与固定 NumPy 1.26 版本兼容的构建。

```bash
python -m pip install opencv-python-headless==4.10.0.84
python "$EXP/benchmark_inference.py" --model "$OUT/model.pt" --data "$DATA" --out "$OUT/local_gpu.json"
```

可查阅[完整 DINOv2 指标](results/dinov2_summary.json)、[DeiT 指标](results/deit_summary.json)、[GPU 计时摘要](results/gpu_summary.json)以及对[电容](results/capacitor1_official.json)和[输液瓶底](results/infusion_bottle_bottom5_official.json)的原版评分复核。此实验使用独立的训练和预测入口，赛事 Docker 仍使用仓库原有入口。
