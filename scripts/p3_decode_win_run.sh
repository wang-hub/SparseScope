#!/bin/bash
# P3 decode：验证 5pp 缺口是否由窗口长度而非预算造成（win=4）
set -u
source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null
V=/root/p2_ascendc/install/vendors/customize
export ASCEND_CUSTOM_OPP_PATH=$V
export LD_LIBRARY_PATH="$V/op_api/lib:/usr/local/Ascend/ascend-toolkit/latest/lib64:${LD_LIBRARY_PATH:-}"
cd /root/p3_src || exit 1

for W in 4 8; do
  echo "=== RUN win=$W $(date +%F_%T) ==="
  python3 -u p3_decode_reuse.py --L 16384 --steps 32 --dens 020 --kind number \
    --depth 0.5 --win "$W" --force 1 \
    --out "/root/p3/decode_reuse_win${W}_number_d020.json"
  echo "=== rc=$? $(date +%F_%T) ==="
  sleep 15
done
echo ALL_DONE $(date +%F_%T)
