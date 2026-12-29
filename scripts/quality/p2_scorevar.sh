#!/bin/bash
# 16K 块打分变体对比（离线 numpy，不需要 NPU）
set -u
ROOT=/home/HwHiAiUser/sparse_attn_p0
docker cp $ROOT/scripts/quality/p2_score_var16k.py mindie:/root/p2_src/ >/dev/null || exit 2
LAYERS=${LAYERS:-0,4,9,13,18,22,27}
DENS=${DENS:-0.1,0.2,0.3}
VAR=${VAR:-pool,qmax,hybrid,token}
OUT=${OUT:-/root/score_var16k.jsonl}
docker exec mindie python3 /root/p2_src/p2_score_var16k.py \
  --root /root/p2_e2e/L16384 --layers "$LAYERS" --densities "$DENS" \
  --variants "$VAR" --out "$OUT"
