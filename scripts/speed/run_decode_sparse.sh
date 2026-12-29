#!/bin/bash
# P3 decode 稀疏 in-model 实测：静态块表 + 预压缩 KV + IFA（dense / s4 / s28 三臂）
# 用法：
#   L=2048 STEPS=4 WARMUP=1 ARMS=dense,s4 bash scripts/speed/run_decode_sparse.sh   # 冒烟
#   L=16384 STEPS=8 WARMUP=2 ARMS=dense,s4,s28 bash scripts/speed/run_decode_sparse.sh
set -u
ROOT="${ROOT:-/home/HwHiAiUser/sparse_attn_p0}"
cd "$ROOT" || exit 2
L=${L:-16384}
STEPS=${STEPS:-8}
WARMUP=${WARMUP:-2}
DENS=${DENS:-020}
BATCHES=${BATCHES:-1,4,8}
ARMS=${ARMS:-dense,s4,s28}
RECALL=${RECALL:-1}
TAG=${TAG:-}

echo "=== stop mindie $(date +%F_%T)"
bash scripts/common/mindie_stop.sh || true
sleep 8

docker exec mindie mkdir -p /root/p3_src /root/p3
docker cp scripts/speed/p3_decode_sparse.py mindie:/root/p3_src/ || exit 2
docker cp scripts/common/p3_model_run.py mindie:/root/p3_src/ || exit 2
docker cp scripts/calibration/p2_tau_calib.py mindie:/root/p3_src/ || exit 2

OUT=/root/p3/decode_sparse_L${L}_d${DENS}${TAG}.json
echo "=== sparse decode L=$L dens=$DENS batches=$BATCHES arms=$ARMS $(date +%F_%T)"
docker exec mindie bash -lc "source /usr/local/Ascend/ascend-toolkit/set_env.sh >/dev/null 2>&1; cd /root/p3_src && python3 -u p3_decode_sparse.py --L $L --batches $BATCHES --steps $STEPS --warmup $WARMUP --dens $DENS --arms $ARMS --recall $RECALL --out $OUT" 2>&1 | tail -40
RC=${PIPESTATUS[0]}
echo "rc=$RC"
docker cp "mindie:$OUT" "$ROOT/decode_sparse_L${L}_d${DENS}${TAG}.json" 2>/dev/null && echo "[copy_out] sparse"

echo "=== start mindie $(date +%F_%T)"
bash scripts/common/mindie_start.sh || true
echo "DECODE_SPARSE_DONE rc=$RC $(date +%F_%T)"
