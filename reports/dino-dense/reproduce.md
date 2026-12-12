# 服务器复跑和推理

本轮使用 `lab-server` 上的 `/home/chenzhaoqiang/qizhi_cup/runs/stage6/dino45_1212_v1`，从该目录执行以下命令。使用项目原有的 Python 3.12 环境、PyTorch 2.8.0+cu128 和一张 RTX 6000 Ada。卡号 3 仅代表本次运行，复跑前检查共享显卡状态。为限制占用，每个实验进程最多使用单卡 10% 的 PyTorch 分配池。

~~~bash
export CUDA_VISIBLE_DEVICES=3 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
sha256sum blend.pt
../../../.venv/bin/python -u src/gpu_blend.py --out reference_repeat
../../../.venv/bin/python -u src/run_dense_dino.py --out dense_repeat
~~~

两个脚本从上三级项目根目录读取 `runs/stage4/full30_v1/Omni-AD-30-release`、`项目记录/第二阶段/验证划分.json` 和 `赛事资料/官方离线评测脚本`。沿用同一个输出目录可在配置一致时按类别续跑。正式结果来自 `reference/summary.json` 与 `dense_v1/summary.json`。

本机在 PatchCore 实验目录运行 `python src/export_gpu_blend.py --out runs/stage6/gpu_export_v1/blend.pt` 可从原有 29 个检查点和 14 个附加特征库导出去重模型。导出脚本拒绝覆盖已有模型。本次同步的模型 SHA-256 为 `1024fa98397cb75c84d62de0e1903f2c30302dfce4d185aaab5bfeffab7bae29`。服务器与本机文件一致。

将上述两份结果分别保存到本机本目录下的 `reference.json` 和 `dense.json`，在仓库根目录运行 `python src/report_dense.py`。脚本校验划分、选型规则、代码校验值和各项宏平均，生成逐类报告与 `recipe.json`。配方只存正常训练图片的文件名、特征数量和选定方法，可在服务器上重建特征库，无需保留热图和按类存储大模型。

## 用固定配方推理

在上述服务器实验目录，使用同一环境并设置 `PYTHONPATH=src`。为每个类别初始化一次模型，重复使用 `predict`。以下示例由调用方提供已知产品类别和 RGB 图像，预测时不读取测试路径、标签或掩码。

~~~python
from pathlib import Path
from frozen_dense import FrozenDense

category = "cloth3"
data = Path("../../../runs/stage4/full30_v1/Omni-AD-30-release")
model = FrozenDense(category, data / category / "train/good")
score, heat = model.predict(rgb_image)
~~~

输入为 PIL RGB 图，输出为整图分数和原图高宽的浮点热图。该接口用于复现实验，仍需独立验证比赛容器的训练与推理接口。

## 固定配方抽查

服务器运行 `../../../.venv/bin/python -u tests/check_frozen_dense.py cloth3 battery_piece work_piece12`，重新加载模型并对需要高分辨率分支的类别用正常图重建特征库。布料 2 张、电池片 3 张、工件 5 张的逐类像素 AP 和像素 F1 与原始记录的最大绝对差均为 0。该检查覆盖 detail、fused 和 reference 三种路径。
