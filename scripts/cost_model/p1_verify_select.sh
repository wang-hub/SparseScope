#!/bin/bash
# P1.3 复核运行包装：与 p1_select.sh 完全相同的容器环境
set -u
docker cp /home/HwHiAiUser/sparse_attn_p0/scripts/cost_model/p1_verify_select.py mindie:/root/p1_verify_select.py >/dev/null 2>&1
docker exec mindie rm -f /root/p1_verify_select.log >/dev/null 2>&1

docker exec mindie bash -c '
  source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null
  export LD_LIBRARY_PATH=/usr/local/Ascend/cann-8.5.0/aarch64-linux/lib64:$LD_LIBRARY_PATH
  python3 /root/p1_verify_select.py' 2>&1 | tee /home/HwHiAiUser/sparse_attn_p0/results/p1/select_verify_$(date +%Y%m%d_%H%M%S).log
