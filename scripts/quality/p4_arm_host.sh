#!/bin/bash
# P4 单臂运行器：在容器内跑一个 (task, selector) 组合，避免 PowerShell 嵌套引号。
#
#   SELECTOR=moba TASK=niah L=2048 KINDS=number DEPTHS=0.5 SEEDS=20261111 \
#     DENS=020 TAG=moba_smoke bash p4_arm_host.sh
#
# 每臂独立 docker exec 进程（310P 同进程多轮长上下文会触发驱动复位）。
set -u
export PATH=/usr/local/bin:/usr/bin:/bin
ROOT=/home/HwHiAiUser/sparse_attn_p0
SRC=$ROOT/scripts
MODEL="${MODEL:-/models/Qwen2.5-14B-Instruct}"
TASK="${TASK:-niah}"
SELECTOR="${SELECTOR:-dense}"
L="${L:-16384}"
DENS="${DENS:-020}"
KINDS="${KINDS:-number,word,uuid}"
DEPTHS="${DEPTHS:-0.1,0.25,0.5,0.65,0.8,0.9}"
SEEDS="${SEEDS:-20261111,20261112}"
NEEDLES="${NEEDLES:-2,4,8}"
DENS_MAP="${DENS_MAP:-}"
MULT="${MULT:-2}"
QPOOL="${QPOOL:-kseg8}"
TAU_DIR="${TAU_DIR:-/root/tau_calib}"
DATA_DIR="${DATA_DIR:-/root/p4_data}"
MAX_SAMPLES="${MAX_SAMPLES:-0}"
OFFSET="${OFFSET:-0}"
PPL_MAX_WIN="${PPL_MAX_WIN:-2}"
STAMP=$(date +%Y%m%d_%H%M%S)
TAG="${TAG:-${SELECTOR}_${TASK}_${STAMP}}"
OUT=$ROOT/results/p4_arm_$TAG
mkdir -p "$OUT"

for f in common/p3_model_run.py quality/p3_niah_tf.py operators/p3_brs.py quality/p4_selectors.py quality/p4_harness.py; do
  docker cp "$SRC/$f" "mindie:/root/p3_src/$(basename "$f")" >/dev/null || { echo "FAIL: docker cp $f"; exit 1; }
done
echo "[ok] scripts synced  TAG=$TAG  OUT=$OUT"

ARGS="--task $TASK --selector $SELECTOR --model $MODEL --L $L --dens $DENS"
ARGS="$ARGS --kinds $KINDS --depths $DEPTHS --seeds $SEEDS --needles $NEEDLES"
ARGS="$ARGS --mult $MULT --qpool $QPOOL --tau-dir $TAU_DIR --data-dir $DATA_DIR"
ARGS="$ARGS --ppl-max-win $PPL_MAX_WIN --offset $OFFSET --max-samples $MAX_SAMPLES"
[ -n "$DENS_MAP" ] && ARGS="$ARGS --dens-map $DENS_MAP"
OUTF="/root/p3/arm_${TAG}.jsonl"
ARGS="$ARGS --out $OUTF"

echo "[run] p4_harness.py $ARGS"
# 可选：限制 TBE 编译池，避免与滞留显存叠加后 OOM（不影响稳态计时，缓存已热时无编译）
ENVS=""
[ -n "${MAX_COMPILE_CORE_NUMBER:-}" ] && ENVS="$ENVS -e MAX_COMPILE_CORE_NUMBER=$MAX_COMPILE_CORE_NUMBER"
[ -n "${TE_PARALLEL_COMPILER:-}" ] && ENVS="$ENVS -e TE_PARALLEL_COMPILER=$TE_PARALLEL_COMPILER"
[ -n "$ENVS" ] && echo "[env]$ENVS"
docker exec $ENVS -e PYTHONUNBUFFERED=1 mindie bash -c \
  "source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null; \
   if [ -f /root/p2_ascendc/install/vendors/customize/bin/set_env.bash ]; then \
     source /root/p2_ascendc/install/vendors/customize/bin/set_env.bash; \
   fi; \
   cd /root/p3_src || exit 1; python3 -u p4_harness.py $ARGS" \
  2>&1 | tee "$OUT/run.log"
rc=${PIPESTATUS[0]}
echo "[arm] rc=$rc"

docker cp "mindie:$OUTF" "$OUT/$(basename "$OUTF")" >/dev/null 2>&1 \
  && echo "[get] $(basename "$OUTF")"
docker cp "mindie:/root/p3/arm_${TAG}.summary.json" "$OUT/arm_${TAG}.summary.json" >/dev/null 2>&1 \
  && echo "[get] arm_${TAG}.summary.json"
exit $rc
