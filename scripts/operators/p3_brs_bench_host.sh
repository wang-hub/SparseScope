#!/bin/bash
# 宿主机：把容器内耗时脚本推进去并执行（BENCH 连发）
set -u
docker cp /home/HwHiAiUser/sparse_attn_p0/scripts/operators/p2_brs_bench.sh mindie:/root/p2_src/ >/dev/null
docker exec mindie bash -lc '
CASES="2 3" BENCH=${BENCH:-20} bash /root/p2_src/p2_brs_bench.sh
'
