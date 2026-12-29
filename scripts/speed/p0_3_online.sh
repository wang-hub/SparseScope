#!/bin/bash
# P0-3 在线 TTFT 直测（宿主侧驱动）
#
# 三算子并行加载（各自独立 install 根，靠符号认领 libcust_opapi.so）：
#   BlockScoreSelect  -> /root/p2_ascendc/install_bss
#   BlockRerankSelect -> /root/p2_ascendc/install
#   SparseFlashAttn   -> /root/p2_ascendc/install_sfa
#
# 用法:
#   bash p0_3_online.sh                 # 默认 online 臂，16K d020，3+1 次
#   ARMS=both bash p0_3_online.sh       # 稠密臂 + 在线臂（同一会话，消除热漂移）
#   ARMS=dense bash p0_3_online.sh      # 只测稠密臂
#   FORCE=1 bash p0_3_online.sh         # 忽略「扫描在跑」的拦截（会污染计时，勿用）
set -u
ROOT=/home/HwHiAiUser/sparse_attn_p0
ARMS=${ARMS:-online}
L=${L:-16384}
DENS=${DENS:-020}
ITERS=${ITERS:-3}
WARMUP=${WARMUP:-1}
TAU=${TAU:-/root/tau_sweep/tau_d020.npy}
CHECK_LAYER=${CHECK_LAYER:-0}
DENSE_JSON=${DENSE_JSON:-}
OUT=${OUT:-/root/p3/online_ttft_${ARMS}_${L}_${DENS}.json}

if [ "${FORCE:-0}" != "1" ]; then
  n=$(docker exec mindie bash -c 'ps -ef | grep -c "[p]3_niah_tf.py"' 2>/dev/null | tr -d '\r')
  if [ -n "$n" ] && [ "$n" -gt 0 ] 2>/dev/null; then
    echo "REFUSE: p3_niah_tf.py 正在跑（密度扫描），并发会污染计时；确需并行用 FORCE=1"
    exit 4
  fi
fi

docker exec mindie mkdir -p /root/p3_src /root/p3
for f in common/p3_model_run.py operators/p3_bss.py operators/p3_brs.py operators/p3_sfa.py speed/p3_ttft_sfa.py speed/p0_3_ttft_online.py; do
  docker cp "$ROOT/scripts/$f" mindie:/root/p3_src/ >/dev/null || { echo "COPY_FAIL $f"; exit 2; }
done

B=/root/p2_ascendc/install_bss/vendors/customize
R=/root/p2_ascendc/install/vendors/customize
S=/root/p2_ascendc/install_sfa/vendors/customize
EXTRA=""
if [ -n "$DENSE_JSON" ]; then EXTRA="--dense-json $DENSE_JSON"; fi

docker exec mindie bash -c "source /usr/local/Ascend/ascend-toolkit/set_env.sh >/dev/null 2>&1; \
  export ASCEND_CUSTOM_OPP_PATH=$B:$R:$S; \
  export LD_LIBRARY_PATH=$B/op_api/lib:$R/op_api/lib:$S/op_api/lib:/usr/local/Ascend/ascend-toolkit/latest/lib64:\${LD_LIBRARY_PATH:-}; \
  cd /root/p3_src && \
  python3 -u p0_3_ttft_online.py --arms $ARMS --L $L --dens $DENS --tau $TAU \
    --iters $ITERS --warmup $WARMUP --check-layer $CHECK_LAYER $EXTRA --out $OUT; \
  echo rc=\$?"
