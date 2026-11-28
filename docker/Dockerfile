FROM nvidia/cuda:11.8.0-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
ENV OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
RUN apt-get update && apt-get install -y --no-install-recommends python3 python3-pip libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /opt/qzb
RUN python3 -m pip install --no-cache-dir torch==2.5.1 torchvision==0.20.1 \
    --index-url https://download.pytorch.org/whl/cu118
COPY docker/requirements.txt /opt/qzb/docker/requirements.txt
RUN python3 -m pip install --no-cache-dir -r docker/requirements.txt
COPY src /opt/qzb/src
COPY docker/start.sh /opt/qzb/docker/start.sh
RUN mkdir -p /home/apps && ln -s /opt/qzb/docker /home/apps/ats-reasoning-tool
COPY pretrained/resnet18-f37072fd.pth /opt/qzb/pretrained/resnet18-f37072fd.pth
COPY ["赛事资料/官方离线评测脚本/eval_offline.py", "赛事资料/官方离线评测脚本/metrics.py", "/opt/qzb/official_eval/"]
RUN python3 -c "import hashlib,pathlib; p=pathlib.Path('pretrained/resnet18-f37072fd.pth'); assert hashlib.sha256(p.read_bytes()).hexdigest() == 'f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec'"
CMD ["python3", "src/platform_entry.py", "predict"]
