#!/bin/bash
# 真实数据 keep 语义对拍：kernel vs numpy 参考
set -u
docker cp /home/HwHiAiUser/sparse_attn_p0/scripts/operators/p2_keepchk_real.py mindie:/root/p2_src/ >/dev/null
for L in "$@"; do
  echo "=== layer $L ==="
  docker exec mindie python3 /root/p2_src/p2_keepchk_real.py --dir "/root/p2_e2e/L16384/layer$L"
done
