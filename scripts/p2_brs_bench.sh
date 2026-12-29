#!/bin/bash
# 容器内：BlockRerankSelect 单算子耗时（BENCH 连发）
set -u
source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null
V=/root/p2_ascendc/install/vendors/customize
export LD_LIBRARY_PATH="$V/op_api/lib:/usr/local/Ascend/ascend-toolkit/latest/lib64:${LD_LIBRARY_PATH:-}"
export ASCEND_CUSTOM_OPP_PATH="$V"

for c in ${CASES:-2 3}; do
  D=/root/p2_ascendc/brs_work/case$c
  [ -d "$D" ] || { echo "skip case$c"; continue; }
  L=$(awk '$1=="L"{print $2}' "$D/meta.txt")
  echo "=== case$c L=$L ==="
  BENCH=${BENCH:-20} /root/p2_ascendc/brs_test "$D/q.bin" "$D/k.bin" "$D/cand.bin" "$D/cfg.bin" \
    28 4 "$L" 128 "$D/keep.bin" "$D/score.bin" 2>&1 | grep -E "bench|^OK|FAIL"
done
