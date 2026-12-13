# 分工三 · 双尺度 ViT 推理优化与复验

基线取自 `exp/stage5-patchcore` 的 `dfc724f`，依赖 `wht_vit` 的 `e4f4cea`。冻结路由文件为 `reports/wht-surface-60/frozen.json`。仓库所列的 60.75% 来自反复使用的 448 张保留图。本轮没有原始归档权重，用 2,252 张正常图重建模型和 664 个参考模板，比较同一套重建权重上的两条路径。没有重新评测保留图。

## 三人对接

|成员|交付和接收|变更后怎么验收|
|---|---|---|
|一 · 模型|提供训练代码提交、骨干权重摘要、模型版本、模板顺序。把模型和局部特征库成对交给三。|更换权重后重新建库，检查父模型摘要、参考顺序、维度和模板数。|
|二 · 定位与评测|维护开发集清单、冻结配方、官方评分脚本和逐类指标。接收三输出的预测和慢样本清单。|新配方单独编号，先用开发集验证，再与三核实输出格式和延迟。不要在保留集上调参。|
|三 · 推理与交付|维护加载、优化、逐图对照、性能报告和平台接入。把差异样本交回一和二。|对等价优化要求分数、原尺寸热图及固定阈值轮廓全部相同。更改精度的候选另开实验，单独评估。|

上表为本分支建议的交接边界。合入时保留原调用，先开启可选的 `fast=True` 做平台复验。若出现差异或平台退化，切回 `fast=False`。当前没有替换旧镜像。

## 在服务器复跑

在 `team-c-vit` 下执行 `source ./env.sh`，会切换到 `01_code` 并设置缓存目录、Python 路径与 GPU。复跑前检查 GPU 余量，必要时在 source 后修改 `CUDA_VISIBLE_DEVICES`。本轮为 Python 3.10、PyTorch 2.5.1+cu124、OpenCV 4.9.0。`02_data` 引用现有的 images、weights 和 split.json。迁移时保留这些目录名，图片路径按数据根目录解析。

独立克隆缺少外部代码时，在代码根目录执行下面的准备命令。交接包内含固定提交，若从浅克隆开始，先获取 `wht_vit` 历史并确认提交存在。

```bash
set -eo pipefail
mkdir vendor
git archive e4f4cea339b2485e253b65894c0b80bcf84b9219 experiments/vit_ad | tar xf - -C vendor
export PYTHONPATH="$PWD/src/wht_tiles:$PWD/vendor/experiments/vit_ad:${PYTHONPATH:-}"
```

服务器已备好依赖和特征库，可直接在 `01_code` 中执行。第一条跑测试，第二条核验本次已完成的对照并重新生成汇总，第三条另建独立目录重跑全量对照。最后一条仅测 CPU 子模块，使用真实正常图和模拟中间特征，每种路径连续交替测 12 次。

```bash
python -m unittest discover -s tests -v
bash verify_team_c.sh --existing
bash verify_team_c.sh
python check_components_c.py ../02_data/images
```

新实验目录由脚本创建在 `03_runs/verify-XXXXXXXX`，内部保留 `03_runs/paired` 和 `04_reports`。先检查实际退出状态与汇总，再启动评分。若评分中断，保留中间目录供诊断。`--existing` 面向本轮根目录。不要在已完成的结果目录中混入其他模型或配方。

仅在需要重新训练时执行以下命令，模型和特征库必须在同一新目录。归档流程仍保留原模型校验。

```bash
set -e
export BANK=$(mktemp -d "$V/03_runs/bank-XXXXXXXX")
python -u vendor/experiments/vit_ad/vit_ad.py fit --backbone dinov2_small --method multiscale --device cuda --threads 2 --data ../02_data/images --weights ../02_data/weights/dinov2_vits14_pretrain.pth --model "$BANK/model.pt"
python -u src/wht_tiles/rebuild_c.py --bank "$BANK" --data ../02_data/images
bash verify_team_c.sh
```

## 调用和输出

在 `01_code` 下设置 `INPUT` 为服务器内含小写 `.png` 的平铺目录。输出目录须尚不存在。去掉 `--fast` 即可运行参考路径。

```bash
python src/wht_tiles/runtime_c.py --bank "${BANK:-../03_runs/bank}" --data ../03_runs/templates --images "${INPUT:?请指定图片目录}" --out "../03_runs/predict-$(date +%Y%m%d-%H%M%S)" --fast
```

`pred.json` 使用 `test/文件名.png` 作为键，含 `anomaly_score` 和 `anomaly_map`，后者指向 `pred_maps/test` 下的原尺寸浮点数组。服务器的 `03_runs/templates` 已单独保存六张正常铭牌模板。新环境可运行 `python prepare_templates_c.py ../02_data/images ../03_runs/templates` 创建并验证，随后在模板目录执行 `sha256sum -c SHA256SUMS`。实际部署需按比赛要求决定模板是否应在训练阶段生成。模板已校验至解码像素，完整对照运行时使用的是原训练目录。

`fast_c.py` 按冻结配方只计算选中的证据图，复用临时局部热图缓冲区，单独计算电容所需的 pit 分支。`bench_c.py` 每类每路径预热两次，逐图交替先后顺序，计时覆盖已解码 RGB 到阈值 0.5 的轮廓，包含 GPU 同步。逐图先检查原尺寸一致性，再仅保存长边 512 的诊断图。`diagnose_c.py` 计算逐类 AP 与最佳 F1 后取宏平均，未计算 AUPRO，正式验收须使用官方脚本和指定容器。

## 2026 年 12 月 13 日服务器记录

30 类 1,760 张开发图的分数、原尺寸热图和轮廓逐张一致，最大像素差为 0。46 项回归测试通过。共享 RTX 6000 Ada 上，平均耗时从 367.81 降至 249.59 ms，中位数从 121.28 降至 119.83 ms，P95 从 1984.00 降至 1103.24 ms。优化后仍有 1,240 张超过 100 ms。18 类平均耗时下降，`ceramic_wafer` 贡献总净节省时间的 78.4%。`button1` 均值从 306.64 增至 433.50 ms，需在独占 GPU 上复测。

单独测 CPU 时，`button1` 融合中位数从 6.01 降至 2.70 ms，`capacitor1` 后处理从 24.02 降至 10.44 ms，`ceramic_wafer` 暗区融合从 118.83 降至 80.64 ms。每类使用一张真实正常图和固定模拟特征，不含骨干推理，不能外推到完整链路。下一轮优先分段记录编码、局部匹配、原图融合与轮廓各自耗时，再决定是否调整分辨率。
