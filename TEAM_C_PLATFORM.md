# Team C 平台训练与推理

基于 `12f28a9`，保留原训练、推理及旧镜像流程。Team C 使用独立构建目录和显式后端。所需的两个 ViT 模块取自同一仓库 `wht_vit@e4f4cea`，加载前校验源码及冻结配方。开发集实验见 [验证报告](reports/team-c-platform/README.md)。

## 训练输入

只使用正常 PNG。平台入口读取 `$INPUT/original/input_data/images/train`，支持四种方式。

- 按 `产品/train/good/*.png` 组织的子目录。
- 以 `产品__文件名.png` 命名的平铺图片。
- 文件名已打乱的平铺图片可提供训练索引。索引由正常训练图的 SHA-256、产品名、原始文件名组成。文件改动、缺失和重复均会校验。必须确认平台允许携带这份训练元数据才使用该选项。默认镜像不带索引。
- 完全没有类别信息、文件名中无双下划线且未指定索引时，按内容摘要排序，每 80 张一组采样，走通用定位路径。此时产品专用规则不生效，全量精度尚未验证。不能套用带分组实验的成绩。

至少需要 12 张正常参考图。完整分组版在服务器重建时使用了 2,252 张正常图，输出 664 个参考。推理只根据图像特征检索，未把测试文件名作为类别。训练日志的 loss 表示每个参考描述子到其他最近正常参考的平均余弦距离。

## 构建与运行

在仓库根目录执行，所有输出目录均选新路径。只用脚本生成的目录作为 Docker 构建上下文。无需下载其他分支或加入测试数据、原始训练图和官方评分脚本。

```bash
python docker/prepare_team.py --weights "$DINO_WEIGHTS" --out "$CONTEXT"
docker build -t qzb-team-c:1216 "$CONTEXT"
docker run --rm --gpus '"device=0"' -v "$TRAIN_INPUT:/input:ro" -v "$MODEL_DIR:/output" qzb-team-c:1216 python3 src/platform_entry.py train
docker run --rm --gpus '"device=0"' -v "$PRED_INPUT:/input" -v "$DISPLAY:/output" qzb-team-c:1216
```

若需要索引，构建脚本加 `--normal-root "$DATA/images"`。训练完成后将 `output.bin` 放到预测输入挂载目录的 `model/`，平铺图放入 `images/`。输入根目录的 `param.json` 示例为

```json
{"algorithmType":103,"platType":2,"modelPath":"/model/output.bin","imagePath":"/images","cnnParam":{"MinScore":0.5}}
```

`output.bin` 是含清单和逐文件摘要的归档，含模型、局部库、参考顺序、配方、正常铭牌模板。装载时按固定成员列表解包，拒绝额外路径与校验失败。摘要用于检测损坏，不能代替来源认证。完整模型约 4.64 GB，推理临时目录还需约一个模型大小的可写空间。预测在 `/input/pred` 保存原尺寸热图、pred.json 与逐图耗时，在 `/output` 保存轮廓 JSON 和日志。结果落盘且通过状态检查后才写成功。状态检查覆盖编码器权重和 GPU 库张量版本计数。

## 原生服务器复跑

使用已安装 PyTorch、torchvision、Triton 及 docker/requirements.txt 依赖的 Linux CUDA 环境。以下 DATA 指向包含 images、split.json 的目录。先选有足够空闲显存的设备。显存比例默认 0.20，可通过 `TEAM_C_MEMORY_FRACTION` 设置到 (0, 1]。以实测峰值预留余量，不能只看比例。以下环境变量仅作用于当前进程及子进程。

```bash
export QZB_BACKEND=team-c QZB_OPERATORS=pipeline
export NUMPY_MADVISE_HUGEPAGE=0 MALLOC_MMAP_THRESHOLD_=134217728 MALLOC_TRIM_THRESHOLD_=268435456
python src/platform_entry.py train --input "$TRAIN_INPUT" --output "$MODEL_DIR" --weights "$DINO_WEIGHTS"
python stage_development.py "$DATA" "$MODEL_DIR/output.bin" "$MOUNT"
bash docker/start.sh "$MOUNT" "$DISPLAY"
python diagnose_platform.py "$DATA" "$MOUNT" "$RESULT/diagnosis.json"
python bench_pipeline.py "$TEAM_C_ROOT" "$RESULT/pairs.jsonl"
python report_pipeline.py "$RESULT/pairs.jsonl" "$MOUNT" "$DISPLAY" "$RESULT/diagnosis.json" "$RESULT/report.json"
python bench_png.py "$MOUNT/images" "$RESULT/decode.jsonl"
```

平铺索引也可在原生训练时用 `--index /path/to/train-index.json` 指定。原生复测工具创建指向已有图像的符号链接，需在相同文件系统视图中运行。配对脚本沿用历史 Team C 目录，读取 02_data 和 03_runs 下的 bank、templates。测试前取消 QZB_BACKEND 等运行时覆盖，运行 `python -m unittest discover -s tests -v`。

`pipeline` 使用 Triton 并行化颜色计算，提前准备裁图、缩放图并将部分 CPU 信号和局部匹配重叠。可指定 `triton` 回到原算子路径，或指定 `exact` 避免 Triton 编译。可选 `QZB_FAST_PNG=1` 对 8 位灰度和彩色 PNG 使用 OpenCV 解码，其他格式保留 Pillow。默认用 Pillow，配对解码结果仅覆盖本开发集。
