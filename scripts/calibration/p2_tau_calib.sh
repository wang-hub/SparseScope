#!/bin/bash
# τ 标定驱动（板端宿主执行）
#
# 用法:
#   bash p2_tau_calib.sh                # 4 组 16K 全量 dump + merge
#   SMOKE=1 bash p2_tau_calib.sh        # 1 组 2K 冒烟 dump + merge（验证全流程）
# 可配: L B BQ KMIN DENSITIES TAG SMOKE
#
# 稳定性协议：每次 16K 前向都在独立 docker exec 进程里跑，进程间 sleep 20s 并等
# NPU 显存回落，避免 310P 驱动层硬复位（P0 结论）。
set -u
STAMP=$(date +%Y%m%d_%H%M%S)
ROOT=/home/HwHiAiUser/sparse_attn_p0
OUT=$ROOT/results/p2/tau_calib_${TAG:-$STAMP}
mkdir -p "$OUT"
LOG=$OUT/driver.log
exec > >(tee -a "$LOG") 2>&1

SMOKE="${SMOKE:-0}"
L="${L:-16384}"
[ "$SMOKE" = "1" ] && L=2048
B="${B:-128}"
BQ="${BQ:-128}"
KMIN="${KMIN:-4}"
DENSITIES="${DENSITIES:-0.10,0.20,0.30}"
GAP="${GAP:-20}"

echo "=== tau calib start $STAMP ==="
echo "L=$L B=$B BQ=$BQ KMIN=$KMIN DENSITIES=$DENSITIES OUT=$OUT"

docker cp "$ROOT/scripts/calibration/p2_tau_calib.py" mindie:/root/p2_tau_calib.py >/dev/null || {
  echo "FAIL: docker cp p2_tau_calib.py"; exit 1; }

npu_used_mb() {
  # Memory-Usage 列形如 "21732/ 89610"（无空格分隔），npu-smi 格式随版本变化，按数字/数字取
  npu-smi info 2>/dev/null | grep -oE '[0-9]+/ *[0-9]+' | head -1 | tr -d ' ' | cut -d/ -f1
}

wait_npu_free() {
  # 板卡基线占用约 21 GB（历史残留），阈值取 30 GB：只要上一次进程的 15 GB 已释放就放行
  local limit="${1:-30000}" i=0
  while [ $i -lt 60 ]; do
    local used; used=$(npu_used_mb)
    if [ -z "$used" ] || [ "$used" -lt "$limit" ]; then
      echo "[npu] used=${used}MB ok"
      return 0
    fi
    echo "[npu] used=${used}MB waiting..."
    sleep 5; i=$((i + 1))
  done
  echo "[npu] WARN: still ${used}MB after 300s"
  return 1
}

run_dump() {
  local corpus="$1" offset="$2" tag="$3"
  echo ""
  echo "=== dump $tag (corpus=$corpus offset=$offset) ==="
  wait_npu_free 30000 || return 1
  docker exec \
    -e L="$L" -e B="$B" -e BQ="$BQ" \
    mindie bash -c '
      source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null
      export LD_LIBRARY_PATH=/usr/local/Ascend/cann-8.5.0/aarch64-linux/lib64:$LD_LIBRARY_PATH
      python3 /root/p2_tau_calib.py --mode dump --corpus "$0" --offset "$1" \
        --L "$L" --B "$B" --Bq "$BQ" --out "/root/'"$tag"'.npz"
    ' "$corpus" "$offset" 2>&1 | tee "$OUT/${tag}.log"
  rc=${PIPESTATUS[0]}
  if [ "$rc" -ne 0 ] || ! docker exec mindie test -s "/root/${tag}.npz"; then
    echo "FAIL: dump $tag rc=$rc"
    return 1
  fi
  docker cp "mindie:/root/${tag}.npz" "$OUT/${tag}.npz" >/dev/null
  echo "[ok] $tag -> $OUT/${tag}.npz"
  sleep "$GAP"
}

if [ "${MERGE_ONLY:-0}" = "1" ]; then
  echo "=== merge only (复用容器内 /root/*.npz) ==="
  docker exec mindie bash -c "
    rm -rf /root/tau_calib
    python3 /root/p2_tau_calib.py --mode merge \
      --inputs /root/docs0.npz,/root/docs1.npz,/root/code0.npz,/root/code1.npz \
      --out-dir /root/tau_calib --densities '$DENSITIES' --k_min '$KMIN'
  " 2>&1 | tee "$OUT/merge.log"
  rc=${PIPESTATUS[0]}
  if [ "$rc" -ne 0 ]; then echo "FAIL: merge rc=$rc"; exit 1; fi
  docker cp mindie:/root/tau_calib "$OUT/tau_calib" >/dev/null
  echo "OUT=$OUT"; exit 0
fi

if [ "${DIAG:-0}" = "1" ]; then
  L=2048
  echo "=== score diag (L=$L) ==="
  docker exec -e L="$L" -e B="$B" -e BQ="$BQ" \
    -e LAYERS="${LAYERS:-0,4,9,13,18,22,27}" -e HEADS="${HEADS:-0,3,7,10,14,17,21,24}" \
    mindie bash -c '
    source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null
    export LD_LIBRARY_PATH=/usr/local/Ascend/cann-8.5.0/aarch64-linux/lib64:$LD_LIBRARY_PATH
    python3 /root/p2_tau_calib.py --mode diag --corpus docs --offset 0 \
      --L "$L" --B "$B" --Bq "$BQ" \
      --layers "$LAYERS" --heads "$HEADS" \
      --out-json /root/score_diag.json
  ' 2>&1 | tee "$OUT/diag.log"
  rc=${PIPESTATUS[0]}
  if [ "$rc" -ne 0 ]; then echo "FAIL: diag rc=$rc"; exit 1; fi
  docker cp mindie:/root/score_diag.json "$OUT/score_diag.json" >/dev/null
  docker cp mindie:/root/score_diag_raw.npz "$OUT/score_diag_raw.npz" >/dev/null
  echo "OUT=$OUT"; exit 0
fi

if [ "$SMOKE" = "1" ]; then
  run_dump docs 0 smoke_docs0 || exit 1
  MERGE_INPUTS=/root/smoke_docs0.npz
else
  run_dump docs 0 docs0 || exit 1
  run_dump docs "$L" docs1 || exit 1
  run_dump code 0 code0 || exit 1
  run_dump code "$L" code1 || exit 1
  MERGE_INPUTS=/root/docs0.npz,/root/docs1.npz,/root/code0.npz,/root/code1.npz
fi

echo ""
echo "=== merge ==="
docker exec mindie bash -c "
  rm -rf /root/tau_calib
  python3 /root/p2_tau_calib.py --mode merge \
    --inputs $MERGE_INPUTS \
    --out-dir /root/tau_calib --densities '$DENSITIES' --k_min '$KMIN'
" 2>&1 | tee "$OUT/merge.log"
rc=${PIPESTATUS[0]}
if [ "$rc" -ne 0 ]; then echo "FAIL: merge rc=$rc"; exit 1; fi

docker cp mindie:/root/tau_calib "$OUT/tau_calib" >/dev/null
echo ""
echo "=== done ==="
ls -la "$OUT/tau_calib"
echo "OUT=$OUT"
