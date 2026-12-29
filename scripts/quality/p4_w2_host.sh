#!/bin/bash
# W2 编排：选择质量矩阵 + 任务集扩展 + 同类方法端到端
#
#   PHASE=matrix bash p4_w2_host.sh   # 7 个同类选择器，一次 dense 前向抓 Q/K，36 任务 @ d020
#   PHASE=niah   bash p4_w2_host.sh   # 本文两段式 + 单段 kseg8，niah 36 任务 @ d020
#   PHASE=exp    bash p4_w2_host.sh   # dense/twostage × RULER/LongBench2/PPL
#   PHASE=e2e    bash p4_w2_host.sh   # Quest/MoBA 端到端（同 kernel 换选择器）
#   PHASE=all    bash p4_w2_host.sh   # 按 matrix → niah → exp → e2e 串行（推荐 nohup setsid）
#
# 可裁剪：
#   SELS="quest moba"  TASKS="ruler ppl"  ARMS="dense twostage"  FORCE=1
#   NIAH_SELS="twostage single"（single 需 14B 的 kseg8 τ 表，默认只跑 twostage）
#   RULER_CHUNK=40  LB_CHUNK=12  PPL_MAX_WIN=2
#   TAU_DIR=/root/tau_kseg8_qwen（single 臂的 kseg8 τ 表，必须与 14B 形状一致）
#
# 稳定性：每个 (task, selector, chunk) 都是独立 docker exec 进程，块间 GAP 秒；
#         长任务集按 offset/max-samples 分块，规避同进程长上下文驱动复位。
# 断点续跑：结果按 <sel>__<task>.jsonl 落盘，已存在即跳过（FORCE=1 强制重跑）。
set -u
export PATH=/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin
ROOT=/home/HwHiAiUser/sparse_attn_p0
SRC=$ROOT/scripts
MODEL="${MODEL:-/models/Qwen2.5-14B-Instruct}"
L="${L:-16384}"
DENS="${DENS:-020}"
GAP="${GAP:-20}"
PHASE="${PHASE:-all}"
SELS="${SELS:-quest infllm moba xattn static random oracle}"
ARMS="${ARMS:-dense twostage}"
TASKS="${TASKS:-ruler longbench2 ppl}"
E2E="${E2E:-quest moba}"
NIAH_SELS="${NIAH_SELS:-twostage}"
TAU_DIR="${TAU_DIR:-/root/tau_kseg8_qwen}"
RULER_CHUNK="${RULER_CHUNK:-40}"
LB_CHUNK="${LB_CHUNK:-12}"
PPL_MAX_WIN="${PPL_MAX_WIN:-1}"
PPL_DOCS="${PPL_DOCS:-10}"
STAMP=$(date +%Y%m%d_%H%M%S)
BASE=$ROOT/results/p4_w2_$STAMP
MERGED=$BASE/merged
mkdir -p "$MERGED"
exec > >(tee -a "$BASE/driver.log") 2>&1

echo "=== P4 W2 start $(date '+%F %T') PHASE=$PHASE L=$L DENS=$DENS ==="
echo "BASE=$BASE"
echo "SELS=$SELS ARMS=$ARMS TASKS=$TASKS E2E=$E2E TAU_DIR=$TAU_DIR"

for f in common/p3_model_run.py quality/p3_niah_tf.py operators/p3_brs.py quality/p4_selectors.py quality/p4_harness.py quality/p4_sel_matrix.py; do
  docker cp "$SRC/$f" "mindie:/root/p3_src/$(basename "$f")" >/dev/null || { echo "FAIL cp $f"; exit 1; }
done
echo "[ok] scripts synced"

# 跑一个臂：tag task selector offset maxs
run_arm() {
  local tag=$1 task=$2 sel=$3 off=$4 maxs=$5
  local outdir=$ROOT/results/p4_arm_$tag
  local dst=$MERGED/${sel}__${task}
  if [ -f "$dst.jsonl" ] && [ "${FORCE:-0}" != "1" ]; then
    echo "[skip] $dst.jsonl exists"
    return 0
  fi
  echo ""
  echo "=== arm $tag $(date '+%F %T') ==="
  TAG="$tag" TASK="$task" SELECTOR="$sel" OFFSET="$off" MAX_SAMPLES="$maxs" \
    L="$L" DENS="$DENS" MODEL="$MODEL" PPL_MAX_WIN="$PPL_MAX_WIN" TAU_DIR="$TAU_DIR" \
    bash "$SRC/quality/p4_arm_host.sh"
  local rc=$?
  local part=$outdir/arm_${tag}.jsonl
  if [ -f "$part" ]; then
    cat "$part" >> "$dst.part"
    echo "[part] $(wc -l < "$part") rows -> $dst.part"
  else
    echo "[warn] missing $part (rc=$rc)"
  fi
  sleep "$GAP"
}

finalize() {  # selector task
  local sel=$1 task=$2
  local dst=$MERGED/${sel}__${task}
  if [ -f "$dst.part" ]; then
    mv "$dst.part" "$dst.jsonl"
    echo "[merge] $dst.jsonl rows=$(wc -l < "$dst.jsonl")"
  fi
}

# ---------------------------------------------------------------- Phase MATRIX
if [ "$PHASE" = "all" ] || [ "$PHASE" = "matrix" ]; then
  echo "########## PHASE MATRIX ($SELS @ $DENS) ##########"
  OUTF=$MERGED/sel_matrix.jsonl
  if [ -f "$OUTF" ] && [ "${FORCE:-0}" != "1" ]; then
    echo "[skip] $OUTF exists"
  else
    echo "=== matrix $(date '+%F %T') ==="
    docker exec -e PYTHONUNBUFFERED=1 mindie bash -c \
      "source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null; cd /root/p3_src || exit 1; \
       python3 -u p4_sel_matrix.py --model $MODEL --L $L --dens $DENS --selectors \"$SELS\" \
       --out /root/p3/sel_matrix.jsonl" 2>&1 | tee "$BASE/matrix.log"
    docker cp mindie:/root/p3/sel_matrix.jsonl "$OUTF" >/dev/null 2>&1 && echo "[get] sel_matrix.jsonl"
    sleep "$GAP"
  fi
fi

# ---------------------------------------------------------------- Phase NIAH
if [ "$PHASE" = "all" ] || [ "$PHASE" = "niah" ]; then
  echo "########## PHASE NIAH ($NIAH_SELS @ $DENS) ##########"
  for sel in $NIAH_SELS; do
    run_arm "niah_${sel}" niah "$sel" 0 0
    finalize "$sel" niah
  done
fi

# ---------------------------------------------------------------- Phase EXP
if [ "$PHASE" = "all" ] || [ "$PHASE" = "exp" ]; then
  echo "########## PHASE EXP ($ARMS × $TASKS @ $DENS) ##########"
  for sel in $ARMS; do
    case " $TASKS " in *" ruler "*)
      # RULER 160 条 → 4 块 × 40
      for k in 0 1 2 3; do
        run_arm "${sel}_ruler_c$k" ruler "$sel" $((k * RULER_CHUNK)) "$RULER_CHUNK"
      done
      finalize "$sel" ruler ;;
    esac
    case " $TASKS " in *" longbench2 "*)
      run_arm "${sel}_lb_c0" longbench2 "$sel" 0 "$LB_CHUNK"
      run_arm "${sel}_lb_c1" longbench2 "$sel" "$LB_CHUNK" "$LB_CHUNK"
      finalize "$sel" longbench2 ;;
    esac
    case " $TASKS " in *" ppl "*)
      # lm_head 主导成本：10 篇 × 1 个 16K 窗口 ≈ 20 min/臂，足够判分布退化
      run_arm "${sel}_ppl" ppl "$sel" 0 "$PPL_DOCS"
      finalize "$sel" ppl ;;
    esac
  done
fi

# ---------------------------------------------------------------- Phase E2E
if [ "$PHASE" = "all" ] || [ "$PHASE" = "e2e" ]; then
  echo "########## PHASE E2E ($E2E @ $DENS) ##########"
  for sel in $E2E; do
    run_arm "e2e_${sel}" niah "$sel" 0 0
    finalize "$sel" niah
  done
fi

echo ""
echo "=== P4 W2 done $(date '+%F %T') ==="
ls -la "$MERGED"
