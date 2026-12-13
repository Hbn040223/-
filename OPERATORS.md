# 服务器算子分支

[全量实验结果与逐类对照](reports/team-c-operators/README.md)

以 4b0d5c8 的 fast 模式为参照。原始入口和 --fast 保持可用。新入口需显式选择 --operators exact、--operators triton 或 --operators fp16。无需重新训练。三者共用六张铭牌模板、特征库与冻结配方。环境配置见 TEAM_C_VIT.md。

|参数|执行内容|使用边界|
|---|---|---|
|exact|四线程并行缩放、颜色分块、ECC 模板配准，按配方选择轴线和凹陷特征，复用 1024 缩放|本轮开发集要求原始分数、热图与轮廓完全一致|
|triton|在并行路径上使用 Triton 六模板颜色归约，模糊仍在 CPU|需要可用的 Triton 编译环境，有舍入误差，首次编译不计入预热后耗时|
|fp16|在并行路径上给两次全图 embed 启用 CUDA 自动混合精度，匹配输入转回 FP32|可能改变邻居选择与轮廓，保留为独立实验|

单张图片内复用数据，线程池跨图片复用。输入输出沿用 runtime_c 的约定。建议在独立进程调用，进程内长期使用 Candidate 时结束后调用 close()。

在服务器 team-c-vit 目录执行，INPUT 指向服务器上的平铺 PNG 目录。每次运行使用新的输出目录。

```bash
source ./env.sh
export TRITON_CACHE_DIR="$V/07_cache/triton" TORCHINDUCTOR_CACHE_DIR="$V/07_cache/inductor"
python src/wht_tiles/runtime_c.py --bank "$V/03_runs/bank" --data "$V/03_runs/templates" --images "${INPUT:?指定服务器图片目录}" --out "$V/03_runs/infer-$(date +%s)" --operators exact
```

## 复验

以下命令在 source 后的 01_code 下执行，测试使用已解码 RGB 到阈值 0.5 轮廓的速度。每轮都重新运行参照。运行前检查共享 GPU 余量。以子 shell 跑脚本，失败时退出以防启动后续阶段。

```bash
(
set -e
python -m unittest discover -s tests -v
R=$(mktemp -d "$V/03_runs/operators-XXXXXXXX")
python -u src/wht_tiles/verify_operators.py "$V" "$R/development"
python -u compare_operators.py "$V" "$R/development/pairs.jsonl" "$R/comparison"
python report_operators.py "$R" "$R/report"
)
```

上一轮 verify_team_c.sh --existing 会核验旧代码摘要，只在原提交使用。这里的报告检查 1760 张开发图覆盖与逐图一致性。比较脚本按产品在内存中完成诊断后释放热图，输出顺序为像素 AP、像素最佳 F1、整图 AP、整图最佳 F1。正式评测仍需官方脚本。交接时只传代码，模型及图片留在服务器。
