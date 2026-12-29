#!/bin/bash
# P1.2 打分代理 bench 宿主包装：容器内跑 bench_score.py，CSV 直写后拷回持久目录
set -u
STAMP=$(date +%Y%m%d_%H%M%S)
OUT=/home/HwHiAiUser/sparse_attn_p0/results/p1
mkdir -p "$OUT"
CSV=$OUT/score_${STAMP}.csv
ERR=$OUT/score_${STAMP}.log

docker cp /home/HwHiAiUser/sparse_attn_p0/scripts/cost_model/bench_score.py mindie:/root/bench_score.py >/dev/null 2>&1

docker exec -e L="${L:-16384}" -e H="${H:-4}" -e D="${D:-128}" \
  -e ITERS="${ITERS:-20}" -e ROUNDS="${ROUNDS:-5}" -e WARMUP="${WARMUP:-5}" \
  -e BLOCKS="${BLOCKS:-64,128,256}" -e OUT_CSV=/root/p1_score.csv \
  mindie bash -c '
  source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null
  export LD_LIBRARY_PATH=/usr/local/Ascend/cann-8.5.0/aarch64-linux/lib64:$LD_LIBRARY_PATH
  python3 /root/bench_score.py' 2>"$ERR"
RC=$?

docker cp mindie:/root/p1_score.csv "$CSV" >/dev/null 2>&1

echo "RC=$RC"
echo "CSV=$CSV"
echo "LOG=$ERR"
echo "=== tail log ==="
tail -30 "$ERR"
