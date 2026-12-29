#!/bin/bash
# W3 端到端基线臂：稠密 / Quest / InfLLM 串行，每臂一个独立 docker exec 进程。
#
#   bash p4_w3_launch.sh            # 默认三臂
#   ARMS="dense quest" bash p4_w3_launch.sh
#
# 前置：容器 mindie 已启动；/root/tau_kseg8_qwen 与 /root/p4_data 已就绪；
#       当前安装态需含 BlockRerankSelect（两段式对照臂另跑）。
set -u
cd "$(dirname "$0")"
export PATH=/usr/local/bin:/usr/bin:/bin

ARMS="${ARMS:-dense quest infllm}"
# 14B 权重 ~30 GB，TBE 编译池默认 16 worker 合计约 53 GB，叠加后会把非 attention
# 路径拖慢 2 倍以上（实测 87.21 s 的假 TTFT），故压到 2。
export MAX_COMPILE_CORE_NUMBER=2
export TE_PARALLEL_COMPILER=2

for s in $ARMS; do
  echo "=== [w3] arm=$s  $(date +%H:%M:%S) ==="
  SELECTOR="$s" TAG="e2e_$s" \
    MODEL=/models/Qwen2.5-14B-Instruct L=16384 DENS=020 \
    TAU_DIR=/root/tau_kseg8_qwen PPL_MAX_WIN=1 \
    bash p4_arm_host.sh
  echo "=== [w3] arm=$s rc=$? ==="
done
