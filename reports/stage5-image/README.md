# 命题 1 第五阶段镜像验收

2026 年 11 月 28 日，团队在 RTX 6000 Ada 上验证了长边 256 的单层基线。参赛程序来自提交 `9e0f0d8`。镜像使用 Ubuntu 22.04、Python 3.10.12、PyTorch 2.5.1+cu118 和 Torchvision 0.20.1+cu118。

## 镜像交接

在构建账号的服务器主目录下，ZIP 位于 `~/qizhi_cup/runs/stage5/image_build_v1/qizhi-task1-stage5.zip`。大小为 4,555,797,745 字节，低于 5 GB。ZIP 的 SHA-256 为 `43d266a8bb9f2dfd7590838a69849e29321f24e5d0c2ffe35920bdd851995606`。回读 ZIP 后已核对 CRC、镜像配置和全部 10 层的内容摘要。[归档记录](archive-verification.json)

取得 ZIP 后，可在有 Docker 权限的 Linux 环境核对校验值并加载镜像。

```bash
sha256sum qizhi-task1-stage5.zip
unzip -p qizhi-task1-stage5.zip qizhi-task1-stage5.tar | docker load
docker image inspect qizhi-task1:stage5
```

## 实测结果

- 使用全新解包的镜像文件系统，通过 PRoot 挂载主机 NVIDIA 驱动。在 19 张正常织带图上训练并重载模型，再通过平台启动脚本预测 3 张开发图。与先前 GPU 基线逐张对照，整图分数一致、逐像素最大绝对差为 0、轮廓一致。推理期间模型状态保持冻结。[GPU 验收](gpu-verification.json)
- 官方脚本按默认长边 512 匹配全部 3 张图，返回七项指标。像素 AP 为 0.2394，像素 F1 为 0.3500。样本范围仅限本次织带联调。[官方离线评分](official-metrics.json)
- 同卡复测记录到的整进程显存最高为训练 560 MiB、推理 530 MiB。三次预热后，逐图耗时约 209、4612、140 ms，三张均超过 100 ms。下一轮应优先对第二张图分段计时。Docker 服务实际加载和赛事平台联调仍待验证。[显存与耗时](runtime-measurement.json)

## 在已有服务器构建目录复验

下面的脚本复用比赛服务器已有的 OCI 镜像、工具目录、解包结果和固定开发样本。将 `REPO` 设为本仓库的绝对路径，在构建账号下运行。归档脚本使用 Python 3.11 及以上版本，GPU 验收脚本使用服务器已安装 NumPy 的比赛环境。

```bash
cd ~/qizhi_cup/runs/stage5/image_build_v1
python3 "$REPO/docker/export_stage5_oci.py"
../../../.venv/bin/python "$REPO/tests/check_stage5_image_gpu.py"
../../../.venv/bin/python "$REPO/tests/check_stage5_image_gpu.py" --measure-existing
```
