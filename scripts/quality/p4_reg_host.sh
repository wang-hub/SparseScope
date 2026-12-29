#!/bin/bash
# P4 harness 回归：同一 36 任务上，p4_harness.py --selector dense 必须与 p3_niah_tf.py --mode dense 逐位一致
#
#   SMOKE=1 bash p4_reg_host.sh    # 2K 单任务快检（两臂 + 一个 selector 冒烟）
#   bash p4_reg_host.sh            # 16K × 36 任务（两臂，串行）
#
# 稳定性：每臂独立 docker exec 进程（310P 同进程多轮长上下文会触发驱动复位）。
set -u
export PATH=/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin
ROOT=/home/HwHiAiUser/sparse_attn_p0
SRC=$ROOT/scripts
STAMP=$(date +%Y%m%d_%H%M%S)
OUT=$ROOT/results/p4_reg_${TAG:-$STAMP}
mkdir -p "$OUT"
LOG=$OUT/driver.log
exec > >(tee -a "$LOG") 2>&1

SMOKE="${SMOKE:-0}"
MODEL="${MODEL:-/models/Qwen2.5-14B-Instruct}"
L="${L:-16384}"
KINDS="${KINDS:-number,word,uuid}"
DEPTHS="${DEPTHS:-0.1,0.25,0.5,0.65,0.8,0.9}"
SEEDS="${SEEDS:-20261111,20261112}"
GAP="${GAP:-15}"
if [ "$SMOKE" = "1" ]; then
  L=2048; KINDS=number; DEPTHS=0.5; SEEDS=20261111
fi

echo "=== P4 regression start $(date '+%F %T') ==="
echo "MODEL=$MODEL L=$L KINDS=$KINDS DEPTHS=$DEPTHS SEEDS=$SEEDS SMOKE=$SMOKE"
echo "OUT=$OUT"

for f in common/p3_model_run.py quality/p3_niah_tf.py operators/p3_brs.py quality/p4_selectors.py quality/p4_harness.py; do
  docker cp "$SRC/$f" "mindie:/root/p3_src/$(basename "$f")" >/dev/null || { echo "FAIL: docker cp $f"; exit 1; }
done
echo "[ok] scripts synced"

run_arm() {
  local tag="$1"; local cmd="$2"
  echo ""
  echo "=== arm $tag $(date '+%F %T') ==="
  docker exec -e PYTHONUNBUFFERED=1 mindie bash -c \
    "source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null; cd /root/p3_src || exit 1; $cmd" \
    2>&1 | tee "$OUT/${tag}.log"
  local rc=${PIPESTATUS[0]}
  echo "[arm $tag] rc=$rc"
  sleep "$GAP"
  return $rc
}

COMMON="--model $MODEL --L $L --kinds $KINDS --depths $DEPTHS --seeds $SEEDS"

# 臂 A：现有评测脚本（参考口径）
run_arm tf_dense "python3 -u p3_niah_tf.py --mode dense $COMMON --out /root/p3/reg_tf_dense.json"

# 臂 B：新骨架，dense 必须与臂 A 逐位一致
run_arm p4_dense "python3 -u p4_harness.py --task niah --selector dense $COMMON --out /root/p3/reg_p4_dense.jsonl"

# 冒烟时额外跑一个同类选择器，验证 selector 分支与命中率记录链路
if [ "$SMOKE" = "1" ]; then
  run_arm p4_moba "python3 -u p4_harness.py --task niah --selector moba --dens 020 $COMMON --out /root/p3/reg_p4_moba.jsonl"
fi

for f in reg_tf_dense.json reg_p4_dense.jsonl reg_p4_moba.jsonl; do
  docker cp "mindie:/root/p3/$f" "$OUT/$f" >/dev/null 2>&1 && echo "[get] $f"
done

echo ""
echo "=== P4 regression done $(date '+%F %T') ==="
ls -la "$OUT"
