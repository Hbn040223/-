# 第五届启智杯 · 命题 1 工业图像异常检测与定位

[Team C 独立平台版及复跑命令](TEAM_C_PLATFORM.md) · [服务器验证结果](reports/team-c-platform/README.md)

基线用冻结的 ImageNet ResNet-18 提取特征，按产品用正常样本拟合特征均值与方差。推理输出整图异常分数和原尺寸像素异常图。官方离线评测计算像素 F1、像素 AP、整图 F1、整图 AP 和像素 AUPRO。

## 当前实验结果

当前保留的精度版本为 **60.75% 像素 AP**，标签为 `qizhi-pixel-ap-60.75`。沿用同一组 29 类、448 张保留图，像素 F1 为 61.18%，AUPRO 为 90.44%，整图 AP 为 92.63%。保留图已多次用于对照，成绩仅供内部比较。该版本的推理入口为 [surface_maps.predict](src/wht_tiles/surface_maps.py)，配合 [冻结配方](reports/wht-surface-60/frozen.json)、正常铭牌模板及前序实验的两份特征库使用。仓库中的旧平台镜像还没有集成这一版。

复核记录见 [稳定性回退](reports/wht-stable-60/README.md)、[四类优化](reports/wht-focus-60/README.md)、[追加两类](reports/wht-surface-60/README.md)。[30 类通用方法对照](reports/wht-global-30/README.md)重新运行了 1,760 张开发图和 448 张保留图，原配方的像素 AP 分别为 58.79% 和 60.75%。五个通用候选均未通过预设门槛。

[wCoat 加高分辨率局部裁图对照](reports/wht-tiles-55/README.md)在固定的 29 类、448 张保留图上仅凭输入图像检索投票路由，将像素 AP 从 wCoat 原版的 53.49% 提至 **55.28%**（+1.79 个百分点），像素 F1 从 54.38% 提至 **56.14%**，像素 AUPRO 从 87.79% 提至 **89.43%**，整图 AP 保持 92.63%，五项加权从 71.80% 提至 **72.92%**（选型仅在固定 536 张开发子集上冻结，尚未完成比赛时延与容器验收）。

[服务器 DINOv2 高分辨率定位实验](reports/dino-dense/README.md)在同一批 29 类、448 张保留图上将像素 AP 从 43.21% 提至 **49.09%**，像素 F1 从 48.70% 提至 **52.74%**，整图 AP 保持 90.29%。以 536 张开发图按类别选定高分辨率整图匹配、热图融合或原方案。保留集已多次使用。结果用于离线对照，尚未完成比赛容器和时延验收。[固定配方与复跑说明](reports/dino-dense/reproduce.md)

第五阶段的训练与推理合并镜像已完成归档和 GPU 样本验收，ZIP 为 4.56 GB。三张织带开发图逐张复现基线，100 ms 时延目标仍待解决。镜像位置、校验值、复验命令和原始记录见[第五阶段镜像验收](reports/stage5-image/README.md)。

第四阶段的单层 256 基线使用 2,252 张正常图拟合，在 30 类共 1,760 张开发图上完成官方离线评测。按类别等权平均，像素 AP 为 0.2000，像素 F1 为 0.2751，像素 AUPRO 为 0.7792，整图 AP 为 0.9226，整图 F1 为 0.8922。448 张保留图留待最终验证。

第五阶段在相同的 121 张开发图上比较输入尺寸。下表两组均使用 ResNet-18 的 layer2，每种尺寸分别以相同的正常图拟合。

| 产品 | 开发图 | 像素 AP，256 → 384 | 像素 F1，256 → 384 | 整图 AP，256 → 384 |
| --- | ---: | ---: | ---: | ---: |
| 输液瓶底 | 34 | 0.0084 → 0.0594 | 0.0373 → 0.1324 | 0.8399 → 0.8292 |
| 电容 | 87 | 0.0111 → 0.0114 | 0.0260 → 0.0265 | 0.9652 → 0.9752 |

补齐其余 28 类后，384 的全类宏平均为像素 AP 0.1976、像素 F1 0.2700、像素 AUPRO 0.8068、整图 AP 0.9198、整图 F1 0.8881。18 类像素 AP 提升，但咖啡杯盖、纽扣和空调滤网的回落幅度较大。保留单层 256 作为统一基线。浅深层融合在先导实验中改善了输液瓶底的像素 AP 和 F1，电容的三项定位指标均下降。正式平台 24 GB 容器仍待验收。

## 准备环境和文件

建议使用 Python 3.10 或 3.11。按本机硬件安装配套版本的 PyTorch 和 Torchvision，再安装项目依赖。服务器或容器可参考 `docker/Dockerfile` 中使用的版本。

```powershell
python -m pip install -r docker/requirements.txt
```

- 将比赛发放的完整数据准备到 `Omni-AD-30-release/`，或运行时通过 `--data-root` 指向现有数据目录。正常训练图片位于各产品的 `train/good/`。
- 从 Torchvision 官方地址取得 `resnet18-f37072fd.pth`，存到 `pretrained/`。训练会核对 SHA-256。已有比赛项目缓存的队友可复用相同文件。[官方权重](https://download.pytorch.org/models/resnet18-f37072fd.pth)
- 从赛事下载并解压官方离线评测脚本，准备好同目录中的 `eval_offline.py` 和 `metrics.py`。Docker 构建时使用 `赛事资料/官方离线评测脚本/` 下的这两个文件。

数据、权重、官方资料和完整的运行产物由各成员在各自的工作目录准备。

## 合并镜像的构建与平台配置

在仓库根目录准备构建输入，参数可指向仓库外的既有文件。打包程序核对权重与官方评测脚本的 SHA-256，把 Dockerfile、运行依赖清单和训练、推理源码一并写入 TAR。输出文件名须是新路径。

```bash
python docker/prepare_context.py --weights pretrained/resnet18-f37072fd.pth --official-dir "赛事资料/官方离线评测脚本" --out qizhi-context.tar
docker build -t qizhi-task1:stage5 -f docker/Dockerfile - < qizhi-context.tar
```

第二行在具备 Docker 的 Linux 环境中运行。平台训练模板沿用训练库说明书的五个变量，容器内训练命令填写 `python3 /opt/qzb/src/platform_entry.py train --input /input --output /output`。推理后台可使用集成规范示例 `cd /home/apps/ats-reasoning-tool/ && sh start.sh /input/ /output/`。推理时 `/input` 需要可写，以便生成 `/input/pred/`。

构建完成后，在目标 GPU 环境验证训练、模型重载、日志、评分文件和轮廓回显，再使用 `docker save` 导出合并镜像并生成 ZIP，核对压缩后 5G 限制。训练和推理都使用这一份镜像。

## 跑一次小样本基线

以下命令从仓库根目录运行。第一、二条核查官方数据并生成固定验证清单。已有同一版清单时，可直接在第三条通过 `--split` 指定它。

```powershell
python src/audit_dataset.py Omni-AD-30-release runs/prepare/audit.json
python src/split_validation.py runs/prepare/audit.json runs/prepare/split.json
python src/run_stage3.py --data-root Omni-AD-30-release --split runs/prepare/split.json --weights pretrained/resnet18-f37072fd.pth --official-dir "赛事资料/官方离线评测脚本" --config configs/stage3_cpu.json --out runs/baseline_cpu_01
```

CPU 配置使用饺子和陶瓷片两个类别，每类用 8 张正常图拟合，在日常开发集各取 2 张正常图和 2 张缺陷图评测。有可用 CUDA 环境时，可改用 `configs/stage3_gpu.json`。每次用新的输出目录。结果位于各类别目录下的 `evaluation/result.json`，推理计时见 `pred/inference.json`。

训练使用正常训练集。测试图及掩码用于评估，模型推理只读取图片像素。接口回归检查可运行 `python -m unittest discover -s tests -v`。

## 比较正常训练样本数量

在小样本基线完成后，用同一份固定划分评测饺子和陶瓷片的全部 331 张开发图。两轮固定 CPU、ResNet-18、256 输入和官方评测设置。

```powershell
python src/run_stage3.py --data-root Omni-AD-30-release --split runs/prepare/split.json --weights pretrained/resnet18-f37072fd.pth --official-dir "赛事资料/官方离线评测脚本" --config configs/compare_8_normal_cpu.json --reference-run runs/baseline_cpu_01 --out runs/compare_331/eight_normal
python src/run_stage3.py --data-root Omni-AD-30-release --split runs/prepare/split.json --weights pretrained/resnet18-f37072fd.pth --official-dir "赛事资料/官方离线评测脚本" --config configs/compare_all_normal_cpu.json --out runs/compare_331/all_normal
```

`--reference-run` 复用已有的两类模型，检查它们的训练样本文件名、输入大小、设备和权重来源。若没有旧模型，可省略此项，使用每类按文件名排序的前 8 张正常图重新拟合。两轮会输出 662 份原尺寸异常图，建议预留至少 20 GB。官方像素级评测耗时较长，进度见各类别的 `evaluation/evaluation.log`。

## 对比单层与多层特征

复用全量正常图拟合的单层结果，再运行以下命令。融合模型在 `layer1` 和 `layer2` 分别拟合正常特征统计，再将对齐后的两张异常图等权平均。两版使用同一批训练图和开发图。

```powershell
python src/run_stage3.py --data-root Omni-AD-30-release --split runs/prepare/split.json --weights pretrained/resnet18-f37072fd.pth --official-dir "赛事资料/官方离线评测脚本" --config configs/compare_multilayer_cpu.json --out runs/compare_331/multilayer
```

`predict.py` 从检查点选择特征模式。直接运行 `train.py` 时，可用 `--feature-mode layer1_layer2` 拟合融合模型。

## 第四阶段 · 复现 30 类单层基线

本阶段沿用上一节对照中的 `runs/compare_331/all_normal`。首次运行的队友可先按“训练样本数”对照中的全量正常图配置 `configs/compare_all_normal_cpu.json` 跑完饺子和陶瓷片，再运行余下 28 类。下面以仓库根目录为工作目录，各命令中的数据、权重和清单路径可改为本机位置。训练和评测的输出目录需为新路径。

```powershell
python src/run_stage3.py --data-root Omni-AD-30-release --split runs/prepare/split.json --weights pretrained/resnet18-f37072fd.pth --official-dir "赛事资料/官方离线评测脚本" --config configs/stage4_remaining_cpu.json --out runs/stage4/remaining_single_cpu
python src/summarize_stage4.py --split runs/prepare/split.json --data-root Omni-AD-30-release --runs runs/compare_331/all_normal runs/stage4/remaining_single_cpu --out runs/stage4/report
python src/inspect_stage4_cases.py --result runs/stage4/report/30类基线结果.json --data-root Omni-AD-30-release
```

两组评测应逐一匹配 1,760 张开发图。汇总工具核对每个产品的正常训练文件及官方评测结果，输出五项指标的逐类成绩、宏平均、CPU 训练和推理耗时。难例图并列显示原图、官方标注与固定色标的异常图。

在已有完整比赛数据和 CUDA 的机器上，可单独记录 30 类训练与推理的峰值显存及耗时。计时范围沿用基线训练和推理入口。取得结果后给上述汇总命令加上 `--gpu runs/stage4/gpu/resources.json` 即可生成 CPU 和 GPU 的对照表。

```bash
python src/measure_stage4_gpu.py --data-root Omni-AD-30-release --split runs/prepare/split.json --weights pretrained/resnet18-f37072fd.pth --out runs/stage4/gpu
```

## 第五阶段 · 输液瓶底与电容定位对照

使用第四阶段同一套数据和清单，沿用 `src/run_stage3.py` 的训练、推理和官方评测命令，分别指定以下配置和新输出目录。

| 配置 | 输出目录 | 像素图 | 整图分数 |
| --- | --- | --- | --- |
| `configs/stage5_hard_products_fusion.json` | `runs/stage5/hard_fusion` | 浅深层等权平均 | 从融合图取最高 1% 均值 |
| `configs/stage5_hard_products_deep_score.json` | `runs/stage5/deep_score_model` | 浅深层等权平均 | 从深层图取最高 1% 均值 |
| `configs/stage5_hard_products_384.json` | `runs/stage5/single_384` | 长边 384 的单层基线 | 深层图最高 1% 均值 |

运行以下命令核对单次前向计算的模型是否逐图复现预期分数和像素图，并生成两类汇总和难例图。

```powershell
python src/compare_stage5_fusion.py --baseline runs/stage4/remaining_single_cpu --fusion runs/stage5/hard_fusion --deep-score runs/stage5/deep_score_model --larger runs/stage5/single_384 --data-root Omni-AD-30-release --out runs/stage5/report
```

## 30 类输入尺寸对照的复跑方法

先完成上面的 30 类长边 256 基线及两类长边 384 先导实验。用相同的数据、划分和官方评测脚本运行余下 28 类，再按类别核对两种尺寸的结果。

```powershell
python src/run_stage3.py --data-root Omni-AD-30-release --split runs/prepare/split.json --weights pretrained/resnet18-f37072fd.pth --official-dir "赛事资料/官方离线评测脚本" --config configs/stage5_remaining_384.json --out runs/stage5/remaining_384
python src/compare_full_resolution.py --data-root Omni-AD-30-release --split runs/prepare/split.json --runs-256 runs/compare_331/all_normal runs/stage4/remaining_single_cpu --runs-384 runs/stage5/single_384 runs/stage5/remaining_384 --out runs/stage5/report_30
```

显卡复测沿用 `src/measure_stage4_gpu.py`，加上 `--image-size 384` 并指定新的输出目录。给汇总命令增加 `--gpu-256` 和 `--gpu-384` 并传入对应的 `resources.json`，可以把实际耗时和显存加入报告。

## 复测长边 256 的端到端延迟

从第四阶段的 GPU 运行目录读取逐图日志、匿名图片、分产品模型和预测结果。测速工具自动选出历史超时数量最多的三类，以及零超时中开发图最多的一类。每类取四张，轮换执行顺序；首次逐图核对历史预测和轮廓。

```bash
python src/profile_timeout_cases.py --run runs/stage4/gpu --out runs/latency256/profile
python src/profile_selected_io.py --run runs/stage4/gpu --timings runs/latency256/profile/timings.json --out runs/latency256/io.json
python src/profile_timeout_cases.py --run runs/stage4/gpu --out runs/latency256/decoders --decoder-pair --repeats 6
python src/summarize_timeout_profile.py --timings runs/latency256/profile/timings.json --io runs/latency256/io.json --decoder-pair runs/latency256/decoders/timings.json --out runs/latency256/report.md
```

## 陶瓷片原尺寸异常图输出

长边 256 的陶瓷片输入产生 3170 × 2725 的浮点异常图。使用 `predict.py --reuse-host-array` 可在 CPU 上直接复用传回的 float32 数组。默认入口继续复制输出数组。运行下列程序可分别测得原尺寸恢复、回传、NumPy 复制和轮廓耗时，并在 113 张开发图上核对结果。

```bash
python src/profile_ceramic_tail.py --case runs/stage4/gpu/ceramic_wafer --selection runs/latency256/profile/timings.json --out runs/latency256/ceramic_tail.json
```

## 正常特征库与重叠裁图

两个实验使用输液瓶底和陶瓷片的正常训练图及固定开发集。使用冻结的 ResNet-18 layer2 和长边 256，按产品拟合局部正常特征库。整图版本输出最近邻距离热图。裁图版本从四角取相互重叠的裁片，每片长边 256，按重叠区线性加权拼接热图。两种版本各保存 2,048 个正常特征向量。校准距离时排除同一张训练图提供的向量。参见 [PatchCore 论文](https://arxiv.org/abs/2106.08265)。

```bash
python src/run_stage3.py --data-root Omni-AD-30-release --split runs/prepare/split.json --weights pretrained/resnet18-f37072fd.pth --official-dir "赛事资料/官方离线评测脚本" --config configs/stage5_patchcore.json --out runs/stage5/patchcore
python src/run_stage3.py --data-root Omni-AD-30-release --split runs/prepare/split.json --weights pretrained/resnet18-f37072fd.pth --official-dir "赛事资料/官方离线评测脚本" --config configs/stage5_patchcore_tiles.json --out runs/stage5/patchcore_tiles
python src/compare_patchcore.py --baseline runs/stage4/remaining_single_cpu/infusion_bottle_bottom5 runs/compare_331/all_normal/ceramic_wafer --patchcore runs/stage5/patchcore --tiles runs/stage5/patchcore_tiles --official-dir "赛事资料/官方离线评测脚本" --out runs/stage5/patchcore_comparison.json
```

配对测速入口为 `src/measure_patchcore_pair.py`。在其 `--models` 目录中，每个产品建一个子目录，保存同一选择清单 `selection.json` 和对应的 `baseline.bin`、`patchcore.bin`、`tiles.bin` 检查点。对每张原图轮换三种方法的顺序，分别记录 PNG 读取解码和从解码到轮廓的耗时。

## 多层特征与正常特征库

用一次 ResNet-18 前向取得 layer1 和 layer2，在各位置拼接两层特征后拟合正常特征库。两个版本分别在 32 × 32 和 64 × 64 网格上比较，继续使用长边 256、相同训练图、相同开发图及 2,048 个正常向量。两层的逐通道平均平方距离等权参与最近邻距离。

```bash
python src/run_stage3.py --data-root Omni-AD-30-release --split runs/prepare/split.json --weights pretrained/resnet18-f37072fd.pth --official-dir "赛事资料/官方离线评测脚本" --config configs/stage5_patchcore_fused.json --out runs/stage5/patchcore_fused
python src/run_stage3.py --data-root Omni-AD-30-release --split runs/prepare/split.json --weights pretrained/resnet18-f37072fd.pth --official-dir "赛事资料/官方离线评测脚本" --config configs/stage5_patchcore_fine.json --out runs/stage5/patchcore_fine
python src/compare_patchcore.py --baseline runs/stage4/remaining_single_cpu/infusion_bottle_bottom5 runs/compare_331/all_normal/ceramic_wafer --patchcore runs/stage5/patchcore --fused runs/stage5/patchcore_fused --fine runs/stage5/patchcore_fine --official-dir "赛事资料/官方离线评测脚本" --out runs/stage5/patchcore_fusion_comparison.json
```

同卡测速用 `--methods patchcore fused fine`，对应每类模型目录里的 `patchcore.bin`、`fused.bin` 和 `fine.bin`。使用 `--decoded-input` 可以从已解码 RGB 开始，单独比较模型及轮廓处理耗时。可用 `--sample-per-category` 在固定清单上等间距选取样本。

## 三人协作

PatchCore 定位实验、陶瓷片亮度加权和瓶底误报对照见 [实验结果与复跑入口](reports/patchcore-localization/README.md)。

五类本机 DINOv2 + PatchCore 实验的全图、局部裁图及陶瓷亮度增强对照见 [开发集与保留集结果](reports/dino-patchcore-pilot/README.md)。

[29 类统一入口本机复跑](reports/dino-patchcore-pilot/unified-29.md)覆盖 448 张保留图，像素 AP 由 21.94% 提高到 23.39%，整图 AP 保持 90.29%。

[其余 25 类的 DINOv2 全图和裁图对照](reports/dino-expansion/README.md)按开发集冻结配置后，在同一批 448 张保留图上复跑，像素 AP 达到 39.84%，像素 F1 达到 45.98%。

[多层特征和裁图分辨率对照](reports/dino-local-study/README.md)在 14 类上比较两层、四层及 256、336 输入。开发集选定后，29 类统一入口实测像素 AP 为 41.37%。[固定权重热图融合](reports/dino-local-study/blend.md)将 14 类的上版热图与 336 两层热图各取 50%，其余类别不变，29 类离线像素 AP 为 43.19%。融合版尚未接入统一推理入口。

[赛事口径测速报告](reports/stage6-competition-timing/README.md)对应早期冻结版本 `9e0f0d8`。本次像素 AP 为 39.84% 的 DINOv2 方案尚未按该口径完成 GPU 测速。

从最新的 `main` 按任务开分支。完成后发合并申请，写明改动、运行方法和验证结果，请队友复核。各自在独立目录运行实验，记录所用提交、配置和数据划分。
