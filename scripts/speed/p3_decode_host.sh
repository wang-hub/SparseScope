#!/bin/bash
# P3 decode 静态 keep 复用：宿主侧驱动（内部 docker exec mindie）
#
# 为什么需要包装：p3_decode_reuse_run.sh 是容器内脚本（source Ascend 环境、cd /root/p3_src），
# 宿主机没有 Ascend toolkit，直接跑必失败。
set -u
HOST_ROOT=/home/HwHiAiUser/sparse_attn_p0
docker exec mindie mkdir -p /root/p3_src /root/p3
for f in speed/p3_decode_reuse.py speed/p3_decode_reuse_run.sh common/p3_model_run.py; do
  docker cp "$HOST_ROOT/scripts/$f" mindie:/root/p3_src/ >/dev/null || exit 2
done
docker exec mindie bash /root/p3_src/p3_decode_reuse_run.sh
rc=$?
for k in number uuid; do
  for d in 010 020 030; do
    f="decode_reuse_16k_${k}_d${d}.json"
    docker cp "mindie:/root/p3/$f" "$HOST_ROOT/$f" >/dev/null 2>&1 && echo "[copy_out] $f"
  done
done
echo "DECODE_DONE rc=$rc"
exit $rc
