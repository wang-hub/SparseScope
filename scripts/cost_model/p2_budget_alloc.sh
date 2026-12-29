#!/bin/bash
# per-head 密度扫描（离线 numpy，不需要 NPU）；分配求解在本地 p2_budget_alloc_report.py
set -u
ROOT=/home/HwHiAiUser/sparse_attn_p0
docker cp $ROOT/scripts/quality/p2_score_var16k.py mindie:/root/p2_src/ >/dev/null || exit 2
docker cp $ROOT/scripts/cost_model/p2_budget_alloc.py mindie:/root/p2_src/ >/dev/null || exit 2
LAYERS=${LAYERS:-0,4,9,13,18,22,27}
OUT=${OUT:-/root/budget_curves.json}
docker exec mindie python3 /root/p2_src/p2_budget_alloc.py \
  --root /root/p2_e2e/L16384 --layers "$LAYERS" --out "$OUT"
rc=$?
if [ $rc -eq 0 ] && [ "$OUT" = "/root/budget_curves.json" ]; then
  mkdir -p "$ROOT/results"
  docker cp "$OUT" "$ROOT/results/budget_curves.json" >/dev/null 2>&1 \
    && echo "[copy_out] results/budget_curves.json"
fi
exit $rc
