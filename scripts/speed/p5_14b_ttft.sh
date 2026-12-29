#!/bin/bash
# 14B 单模型 TTFT 重测。
# 显存实测（2026-11-26 07:55，TEP=2）：空进程可用 62.9GiB（被杀进程泄漏 24.6GiB），
# 加载 14B 后剩 25.5GiB。编译池按 worker 线性吃显存（约 2.4GiB/worker），
# TEP=2（两条池各 2 个 worker）约 10GiB，留 ~15GiB 给前向。
# 注意：14B/16K 是全新形状，首次 TBE 编译要十几分钟，期间进程单核 100%、日志不动，
# 属正常，不要杀进程（杀掉会丢编译缓存，且设备侧显存会泄漏到下次整机重启）。
set -u
cd /home/HwHiAiUser/sparse_attn_p0 || exit 1
export TEP=2
export MODELS=/models/Qwen2.5-14B-Instruct
export OUT=/root/p5_speed/ttft_Qwen2.5-14B-Instruct.json
export ITERS=2 WARMUP=1 L=16384
bash scripts/speed/p5_host.sh ttft
