#!/bin/bash
# P2.2 参考实现宿主包装：把 p2_ref_sparse_attn.py 拷进 mindie 容器执行
# 用法:
#   bash p2_ref.sh                 # 16K 稠密/masked/gather 三路对拍
#   SELF_TEST=1 bash p2_ref.sh     # 容器内 numpy 自检（不占 NPU）
# 可配: Hq Hkv LS D B BQ SCORE TAU TAUS KMIN CHUNK_Q SEED DEVICE PFA TAG
set -u
STAMP=$(date +%Y%m%d_%H%M%S)
OUT=/home/HwHiAiUser/sparse_attn_p0/results/p2
mkdir -p "$OUT"
TAG="${TAG:-p2_ref}"
LOG=$OUT/${TAG}_${STAMP}.log
JSON=$OUT/${TAG}_${STAMP}.json

docker cp /home/HwHiAiUser/sparse_attn_p0/scripts/reference/p2_ref_sparse_attn.py \
  mindie:/root/p2_ref_sparse_attn.py >/dev/null 2>&1

if [ "${SELF_TEST:-0}" = "1" ]; then
  docker exec mindie bash -c 'python3 /root/p2_ref_sparse_attn.py --self-test' >"$LOG" 2>&1
  RC=$?
  echo "RC=$RC"
  echo "LOG=$LOG"
  echo "=== tail ==="
  tail -40 "$LOG"
  exit $RC
fi

docker exec mindie rm -f /root/p2_ref.json >/dev/null 2>&1
PFA_ARG=""
[ "${PFA:-0}" = "1" ] && PFA_ARG="--pfa"

docker exec \
  -e Hq="${Hq:-28}" -e Hkv="${Hkv:-4}" -e LS="${LS:-16384}" -e D="${D:-128}" \
  -e B="${B:-128}" -e BQ="${BQ:-128}" -e SCORE="${SCORE:-minmax}" \
  -e TAU="${TAU:-0.5}" -e TAUS="${TAUS:-}" -e KMIN="${KMIN:-4}" \
  -e CHUNK_Q="${CHUNK_Q:-1024}" \
  -e SEED="${SEED:-0}" -e DEVICE="${DEVICE:-npu}" -e PFA_ARG="$PFA_ARG" \
  -e GATHER_H="${GATHER_H:-0}" \
  -e OUT_JSON=/root/p2_ref.json \
  mindie bash -c '
  source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null
  export LD_LIBRARY_PATH=/usr/local/Ascend/cann-8.5.0/aarch64-linux/lib64:$LD_LIBRARY_PATH
  python3 /root/p2_ref_sparse_attn.py --backend torch --device "$DEVICE" \
    --Hq "$Hq" --Hkv "$Hkv" --L "$LS" --D "$D" --B "$B" --Bq "$BQ" \
    --score "$SCORE" --tau "$TAU" --k_min "$KMIN" --chunk_q "$CHUNK_Q" \
    --taus "$TAUS" --gather_heads "$GATHER_H" \
    --seed "$SEED" --json "$OUT_JSON" $PFA_ARG' >"$LOG" 2>&1
RC=$?

docker cp mindie:/root/p2_ref.json "$JSON" >/dev/null 2>&1

echo "RC=$RC"
echo "LOG=$LOG"
if [ -s "$JSON" ]; then echo "JSON=$JSON"; else echo "JSON_MISSING"; fi
echo "=== tail ==="
tail -60 "$LOG"
