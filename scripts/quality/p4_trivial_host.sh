#!/bin/bash
# 平凡策略端到端 Δlp：static 滑窗 / sinks-only，与同一批任务的 dense 配对比较。
# 目的：回答「稀疏选块是否必要」——静态窗口与仅 sink 的召回有限，若其端到端损失显著，
# 说明内容相关的选块不是可省略的工程细节。
#
#   SELECTOR=static SEEDS=20261201,20261202,20261203 TAG=static54 bash p4_trivial_host.sh
#
# 默认与 x144/boardA 的 dense_x54 同任务（3 seed × 3 kind × 6 depth = 54）。
set -u
export PATH=/usr/local/bin:/usr/bin:/bin
ROOT="${ROOT:-/home/HwHiAiUser/sparse_attn_p0}"
SRC=$ROOT/scripts
MODEL="${MODEL:-/models/Qwen2.5-7B-Instruct}"
SELECTOR="${SELECTOR:-static}"
L="${L:-16384}"
DENS="${DENS:-020}"
KINDS="${KINDS:-number,word,uuid}"
DEPTHS="${DEPTHS:-0.1,0.25,0.5,0.65,0.8,0.9}"
SEEDS="${SEEDS:-20261201,20261202,20261203}"
STAMP=$(date +%Y%m%d_%H%M%S)
TAG="${TAG:-${SELECTOR}_${STAMP}}"
OUT=$ROOT/results/p4_trivial_$TAG
mkdir -p "$OUT"

for f in common/p3_model_run.py quality/p3_niah_tf.py operators/p3_brs.py quality/p4_selectors.py quality/p4_harness.py; do
  docker cp "$SRC/$f" "mindie:/root/p3_src/$(basename "$f")" >/dev/null || { echo "FAIL: docker cp $f"; exit 1; }
done
echo "[ok] scripts synced  TAG=$TAG  OUT=$OUT"

ARGS="--task niah --selector $SELECTOR --model $MODEL --L $L --dens $DENS"
ARGS="$ARGS --kinds $KINDS --depths $DEPTHS --seeds $SEEDS --k-min 4"
OUTF="/root/p3/trivial_${TAG}.jsonl"
ARGS="$ARGS --out $OUTF"

echo "[run] p4_harness.py $ARGS"
docker exec -e PYTHONUNBUFFERED=1 mindie bash -c \
  "source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null; \
   cd /root/p3_src || exit 1; python3 -u p4_harness.py $ARGS" \
  2>&1 | tee "$OUT/run.log"
rc=${PIPESTATUS[0]}
echo "[arm] rc=$rc"

docker cp "mindie:$OUTF" "$OUT/$(basename "$OUTF")" >/dev/null 2>&1 \
  && echo "[get] $(basename "$OUTF")"
docker cp "mindie:/root/p3/trivial_${TAG}.summary.json" "$OUT/trivial_${TAG}.summary.json" >/dev/null 2>&1 \
  && echo "[get] trivial_${TAG}.summary.json"
exit $rc
