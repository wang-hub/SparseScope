#!/bin/bash
# 为 14B 模型重标定 kseg8 的 τ 表（W2 的 single 臂需要；pool 版 tau_calib_qwen 是 7B 形状，不能用）
#
#   bash p4_tau_host.sh
#   MODEL=/models/Qwen2.5-14B-Instruct OUT_DIR=/root/tau_kseg8_qwen bash p4_tau_host.sh
#
# 口径与 p3_tau_kmean.py 一致：r=s/rowmax 或 (s-rowmin)/range，tau=quantile_{1-density}(r)，
# 语料为 Ascend 文档前 L 个 token，与既有 pool/kmean 标定同一窗口。
set -u
export PATH=/usr/local/bin:/usr/bin:/bin
ROOT=/home/HwHiAiUser/sparse_attn_p0
SRC=$ROOT/scripts
MODEL="${MODEL:-/models/Qwen2.5-14B-Instruct}"
VARIANT="${VARIANT:-kseg8}"
L="${L:-16384}"
DENS="${DENS:-0.10,0.20,0.30}"
OUT_DIR="${OUT_DIR:-/root/tau_kseg8_qwen}"
OUT=$ROOT/results/p4_tau_$(date +%Y%m%d_%H%M%S)
mkdir -p "$OUT"
exec > >(tee -a "$OUT/driver.log") 2>&1

for f in common/p3_model_run.py calibration/p3_tau_kmean.py; do
  docker cp "$SRC/$f" "mindie:/root/p3_src/$(basename "$f")" >/dev/null || { echo "FAIL cp $f"; exit 1; }
done
echo "[ok] scripts synced VARIANT=$VARIANT MODEL=$MODEL L=$L OUT_DIR=$OUT_DIR"

docker exec -e PYTHONUNBUFFERED=1 -e VARIANT="$VARIANT" -e MODEL="$MODEL" -e L="$L" \
  -e DENS="$DENS" -e OUT_DIR="$OUT_DIR" mindie bash -c \
  "source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null; cd /root/p3_src || exit 1; \
   python3 -u p3_tau_kmean.py" 2>&1 | tee "$OUT/tau.log"
rc=${PIPESTATUS[0]}
echo "[tau] rc=$rc"

docker exec mindie bash -c "ls -l $OUT_DIR" 2>&1 | tee -a "$OUT/tau.log"
docker cp "mindie:$OUT_DIR" "$OUT/tau_tables" >/dev/null 2>&1 && echo "[get] tau_tables"
echo "=== tau done $(date '+%F %T') rc=$rc ==="
