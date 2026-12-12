# 第五届启智杯 · 命题 1 工业图像异常检测与定位

基线用冻结的 ImageNet ResNet-18 提取特征，按产品用正常样本拟合特征均值与方差。推理输出整图异常分数和原尺寸像素异常图。官方离线评测计算像素 F1、像素 AP、整图 F1、整图 AP 和像素 AUPRO。

DINOv2 ViT-S/14 的最新模型见[多尺度缺陷定位实验](experiments/vit_ad/MULTISCALE.md)，包含训练方法、30 类固定开发集对照和逐类结果。原版 ViT 的指标与 GPU 计时保留在[共享中心实验](experiments/vit_ad/README.md)。

## 准备环境和文件

建议使用 Python 3.10 或 3.11。按本机硬件安装配套版本的 PyTorch 和 Torchvision，再安装项目依赖。服务器或容器可参考 `docker/Dockerfile` 中使用的版本。

```powershell
python -m pip install -r docker/requirements.txt
```

- 将比赛发放的完整数据准备到 `Omni-AD-30-release/`，或运行时通过 `--data-root` 指向现有数据目录。正常训练图片位于各产品的 `train/good/`。
- 从 Torchvision 官方地址取得 `resnet18-f37072fd.pth`，存到 `pretrained/`。训练会核对 SHA-256。已有比赛项目缓存的队友可复用相同文件。[官方权重](https://download.pytorch.org/models/resnet18-f37072fd.pth)
- 从赛事下载并解压官方离线评测脚本，准备好同目录中的 `eval_offline.py` 和 `metrics.py`。Docker 构建时使用 `赛事资料/官方离线评测脚本/` 下的这两个文件。

数据、权重、官方资料和完整的运行产物由各成员在各自的工作目录准备。

## 跑一次小样本基线

以下命令从仓库根目录运行。第一、二条核查官方数据并生成固定验证清单。已有同一版清单时，可直接在第三条通过 `--split` 指定它。

```powershell
python src/audit_dataset.py Omni-AD-30-release runs/prepare/audit.json
python src/split_validation.py runs/prepare/audit.json runs/prepare/split.json
python src/run_stage3.py --data-root Omni-AD-30-release --split runs/prepare/split.json --weights pretrained/resnet18-f37072fd.pth --official-dir "赛事资料/官方离线评测脚本" --config configs/stage3_cpu.json --out runs/baseline_cpu_01
```

CPU 配置使用饺子和陶瓷片两个类别，每类用 8 张正常图拟合，在日常开发集各取 2 张正常图和 2 张缺陷图评测。有可用 CUDA 环境时，可改用 `configs/stage3_gpu.json`。每次用新的输出目录。结果位于各类别目录下的 `evaluation/result.json`，推理计时见 `pred/inference.json`。

训练使用正常训练集。测试图及掩码用于评估，模型推理只读取图片像素。接口回归检查可运行 `python -m unittest discover -s tests -v`。

## 三人协作

从最新的 `main` 按任务开分支。完成后发合并申请，写明改动、运行方法和验证结果，请队友复核。各自在独立目录运行实验，记录所用提交、配置和数据划分。
