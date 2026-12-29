#!/bin/bash
# P3 decode 静态 keep 复用：16K 下多配置串行（每个配置独立进程，避免同进程长上下文触发驱动复位）
set -u
source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null
cd /root/p3_src || exit 1

for cfg in "020 number 0.5" "010 number 0.5" "030 number 0.5" "020 uuid 0.5"; do
  set -- $cfg
  D=$1; K=$2; P=$3
  echo "=== RUN dens=$D kind=$K depth=$P $(date +%F_%T) ==="
  python3 -u p3_decode_reuse.py --L 16384 --steps 32 --dens "$D" --kind "$K" \
    --depth "$P" --win 2 --force 1 \
    --out "/root/p3/decode_reuse_16k_${K}_d${D}.json"
  echo "=== rc=$? $(date +%F_%T) ==="
  sleep 15
done
echo ALL_DONE $(date +%F_%T)
