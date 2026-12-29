#!/bin/bash
# P1.4 搬运 bench 宿主包装：容器内跑 bench_gather.py，CSV 直写文件后拷回持久目录
set -u
STAMP=$(date +%Y%m%d_%H%M%S)
OUT=/home/HwHiAiUser/sparse_attn_p0/results/p1
mkdir -p "$OUT"
CSV=$OUT/gather_${STAMP}.csv
ERR=$OUT/gather_${STAMP}.log

docker cp /home/HwHiAiUser/sparse_attn_p0/scripts/cost_model/bench_gather.py mindie:/root/bench_gather.py >/dev/null 2>&1

docker exec -e L="${L:-32768}" -e H="${H:-4}" -e D="${D:-128}" \
  -e ITERS="${ITERS:-100}" -e ROUNDS="${ROUNDS:-7}" -e WARMUP="${WARMUP:-20}" \
  -e OUT_CSV=/root/p1_gather.csv \
  mindie bash -c '
  source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null
  export LD_LIBRARY_PATH=/usr/local/Ascend/cann-8.5.0/aarch64-linux/lib64:$LD_LIBRARY_PATH
  python3 /root/bench_gather.py' 2>"$ERR"
RC=$?

docker cp mindie:/root/p1_gather.csv "$CSV" >/dev/null 2>&1

echo "RC=$RC"
echo "CSV=$CSV"
echo "LOG=$ERR"
echo "=== tail log ==="
tail -25 "$ERR"
