#!/bin/bash
# P1.5 计算 bench 宿主包装：容器内跑 bench_compute.py，CSV 直写后拷回持久目录
# 用法: bash p1_compute.sh            # 全量密度扫描
#       VERIFY=1 bash p1_compute.sh   # 只跑正确性校验
set -u
STAMP=$(date +%Y%m%d_%H%M%S)
OUT=/home/HwHiAiUser/sparse_attn_p0/results/p1
mkdir -p "$OUT"
TAG="${TAG:-compute}"
CSV=$OUT/${TAG}_${STAMP}.csv
ERR=$OUT/${TAG}_${STAMP}.log

docker cp /home/HwHiAiUser/sparse_attn_p0/scripts/cost_model/bench_compute.py mindie:/root/bench_compute.py >/dev/null 2>&1
docker exec mindie rm -f /root/p1_compute.csv >/dev/null 2>&1

docker exec -e H="${H:-4}" -e D="${D:-128}" -e BQ="${BQ:-128}" -e KVBLK="${KVBLK:-64}" \
  -e LS="${LS:-4096,8192,16384}" -e DENS="${DENS:-0.1,0.3,0.5,1.0}" \
  -e ITERS="${ITERS:-20}" -e ROUNDS="${ROUNDS:-5}" -e WARMUP="${WARMUP:-5}" \
  -e MEM_BUDGET_MB="${MEM_BUDGET_MB:-768}" -e VERIFY="${VERIFY:-0}" -e ONLY_PFA="${ONLY_PFA:-0}" \
  -e BS="${BS:-}" -e OUT_CSV=/root/p1_compute.csv \
  mindie bash -c '
  source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null
  export LD_LIBRARY_PATH=/usr/local/Ascend/cann-8.5.0/aarch64-linux/lib64:$LD_LIBRARY_PATH
  python3 /root/bench_compute.py' 2>"$ERR"
RC=$?

docker cp mindie:/root/p1_compute.csv "$CSV" >/dev/null 2>&1

echo "RC=$RC"
echo "CSV=$CSV"
echo "LOG=$ERR"
echo "=== tail log ==="
tail -40 "$ERR"
