# 冻结版按赛事口径计时

按赛事答疑，从已解码的 RGB 开始计时，包含图像预处理、模型推理、热图恢复与回传、轮廓生成。文件读取、PNG 解码、结果写盘、模型加载和预热单独排除。各类使用第一张已解码图做预热，每类预热三轮，然后对固定开发划分的所有图各测一次。GPU 测时起点和终点均同步。平均值以全部单图时间等权计算。

冻结代码提交为 `9e0f0d8`。逐类加载已有权重，核对开发划分和三份冻结入口源码的 SHA-256。运行环境为共享服务器的 NVIDIA RTX 6000 Ada Generation，PyTorch 2.8.0+cu128、CUDA 12.8。本轮使用冻结源码和模型在服务器原生环境复测，实际 24 GB 设备及赛事平台验收另行记录。

| 样本 | 平均耗时 | 中位数 | P95 | 最大耗时 | 超过 100 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| 30 类 / 1760 张 | 176.23 ms | 14.45 ms | 81.88 ms | 23292.10 ms | 60/1760 |

本轮全量开发集的平均耗时超过了 100 ms。螺纹件、布料和陶瓷片共 150 张图，占本轮总计时时间的 93.1%。服务器在陶瓷片计时时段有明显共享负载。所有实测时延均计入平均值。

## 按类别计时

| 产品 | 图数 | 平均耗时 | P95 | 单图超过 100 ms |
| --- | ---: | ---: | ---: | ---: |
| screw_thread | 30 | 4807.88 ms | 14925.01 ms | 21/30 |
| cloth3 | 7 | 2050.29 ms | 6358.94 ms | 4/7 |
| ceramic_wafer | 113 | 1150.99 ms | 7992.28 ms | 34/113 |
| work_piece12 | 19 | 29.96 ms | 38.87 ms | 0/19 |
| spindle_top | 14 | 22.70 ms | 29.62 ms | 0/14 |
| remote_control | 54 | 22.65 ms | 30.83 ms | 0/54 |
| coffee_cup_lid1 | 60 | 21.26 ms | 29.97 ms | 0/60 |
| wafer2 | 199 | 19.35 ms | 27.45 ms | 1/199 |
| button1 | 48 | 19.26 ms | 23.26 ms | 0/48 |
| chip1 | 145 | 18.37 ms | 26.18 ms | 0/145 |
| dumplings2 | 218 | 18.16 ms | 26.06 ms | 0/218 |
| silicon_piece1 | 44 | 17.75 ms | 23.00 ms | 0/44 |
| lunch_box_lid | 8 | 15.89 ms | 19.35 ms | 0/8 |
| infusion_bottle_bottom5 | 34 | 10.22 ms | 14.70 ms | 0/34 |
| nameplate7 | 23 | 9.70 ms | 11.87 ms | 0/23 |
| ice_cream_stick | 40 | 9.31 ms | 13.90 ms | 0/40 |
| iron_lattice | 32 | 8.72 ms | 12.57 ms | 0/32 |
| character_string | 87 | 8.38 ms | 16.27 ms | 0/87 |
| work_piece14 | 74 | 7.87 ms | 11.65 ms | 0/74 |
| air_conditioner_filter | 73 | 7.37 ms | 12.32 ms | 0/73 |
| capacitor1 | 87 | 7.22 ms | 11.99 ms | 0/87 |
| battery_piece | 9 | 6.85 ms | 12.22 ms | 0/9 |
| webbing | 3 | 6.77 ms | 9.85 ms | 0/3 |
| battery_tab2 | 42 | 6.48 ms | 16.29 ms | 0/42 |
| work_piece7 | 120 | 6.25 ms | 13.12 ms | 0/120 |
| infusion_pipe_interface2 | 47 | 6.07 ms | 12.33 ms | 0/47 |
| led | 36 | 5.88 ms | 11.74 ms | 0/36 |
| solar_panel | 25 | 5.76 ms | 9.40 ms | 0/25 |
| resistance13 | 19 | 5.54 ms | 8.60 ms | 0/19 |
| capacitor3 | 50 | 5.45 ms | 7.09 ms | 0/50 |

[30 类逐图计时及模型摘要](per-image.json) · [计时脚本](../../src/profile_frozen_timed_inference.py)

## 慢图分段

取均值最高的三类，每类复测至多 8 张最慢图。分段计时在各边界额外做 GPU 同步，和上面的完整路径计时分开记录。

| 产品 | 预处理中位 | 模型前向中位 | 后处理中位 |
| --- | ---: | ---: | ---: |
| screw_thread | 22.33 ms | 1.38 ms | 23.20 ms |
| cloth3 | 22.56 ms | 1.69 ms | 17.34 ms |
| ceramic_wafer | 30.08 ms | 1.60 ms | 53.94 ms |

23 张原先慢图在分段复测中的最长总耗时为 110.15 ms，秒级长尾未复现。三类的模型前向中位数均低于 2 ms。陶瓷片的后处理占用最多，包含热图恢复、回传和轮廓生成。螺纹件和布料的常态开销主要在预处理与后处理。本轮分段数据无法判定此前秒级长尾出自哪一个阶段。

[慢图逐张分段](slow-samples-by-stage.json)

## 复跑

在仓库根目录执行下列命令。在环境变量中指定冻结镜像解包后的程序目录 `FROZEN_APP`、逐类检查点目录 `FROZEN_MODELS`、按类别保存匿名 `inputs` 的开发图目录 `DEVELOPMENT_CASES`，以及与冻结记录一致的划分文件 `FROZEN_SPLIT`。脚本会校验冻结程序、数据划分和各类样本数。 [冻结清单](frozen.json)

```bash
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  python -u src/profile_frozen_timed_inference.py \
  --app "$FROZEN_APP" --models "$FROZEN_MODELS" --images "$DEVELOPMENT_CASES" \
  --frozen reports/stage6-competition-timing/frozen.json --split "$FROZEN_SPLIT" \
  --out runs/stage6/competition_timing
```

全量平均耗时超过 100 ms 时，脚本会自动对均值最高的三类补做分段复测。
