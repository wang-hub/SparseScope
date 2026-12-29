#!/bin/bash
# 选择器微基准宿主侧入口：同步脚本到容器后执行 p4_sel_bench.py
#   bash p4_bench_host.sh 2048           # 只跑 2K
#   bash p4_bench_host.sh 2048,16384
# 日志同时落 /tmp/p4_bench.log，可另开会话 tail 观察（ssh 会话的 stdout 会被整段缓冲）
set -u
ROOT=/home/HwHiAiUser/sparse_attn_p0
L="${1:-2048,16384}"
NH="${NH:-40}"
HKV="${HKV:-8}"
DENS="${DENS:-2000}"
ITERS="${ITERS:-2}"
EXTRA="${EXTRA:-}"
exec > >(tee -a /tmp/p4_bench.log) 2>&1
for f in common/p3_model_run.py quality/p4_selectors.py quality/p4_sel_bench.py; do
  docker cp "$ROOT/scripts/$f" "mindie:/root/p3_src/$(basename "$f")" >/dev/null || { echo "FAIL cp $f"; exit 1; }
done
echo "[bench] start $(date '+%T') L=$L nh=$NH hkv=$HKV iters=$ITERS"
docker exec mindie bash -lc "source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null; cd /root/p3_src && python3 -u p4_sel_bench.py --L $L --nh $NH --hkv $HKV --dens $DENS --iters $ITERS $EXTRA"
echo "[bench] done $(date '+%T')"
