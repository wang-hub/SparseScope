#!/bin/bash
# P1.3 选择 bench 宿主包装：容器内跑 bench_select.py，CSV 直写后拷回持久目录
# 用法: MODE=cpu|npu bash p1_select.sh
set -u
MODE=${MODE:-cpu}
STAMP=$(date +%Y%m%d_%H%M%S)
OUT=/home/HwHiAiUser/sparse_attn_p0/results/p1
mkdir -p "$OUT"
CSV=$OUT/select_${MODE}_${STAMP}.csv
ERR=$OUT/select_${MODE}_${STAMP}.log

docker cp /home/HwHiAiUser/sparse_attn_p0/scripts/cost_model/bench_select.py mindie:/root/bench_select.py >/dev/null 2>&1
docker exec mindie rm -f /root/p1_select.csv >/dev/null 2>&1

docker exec -e MODE="$MODE" -e NBLK="${NBLK:-256,512,1024}" -e MS="${MS:-1,128,512}" \
  -e K="${K:-32}" -e KSWEEP="${KSWEEP:-8,16,32}" -e TAU_Q="${TAU_Q:-0.75}" \
  -e ITERS="${ITERS:-20}" -e ROUNDS="${ROUNDS:-5}" -e WARMUP="${WARMUP:-5}" \
  -e OUT_CSV=/root/p1_select.csv \
  mindie bash -c '
  source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null
  export LD_LIBRARY_PATH=/usr/local/Ascend/cann-8.5.0/aarch64-linux/lib64:$LD_LIBRARY_PATH
  python3 /root/bench_select.py' 2>"$ERR"
RC=$?

docker cp mindie:/root/p1_select.csv "$CSV" >/dev/null 2>&1

echo "RC=$RC"
echo "CSV=$CSV"
echo "LOG=$ERR"
echo "=== tail log ==="
tail -30 "$ERR"
