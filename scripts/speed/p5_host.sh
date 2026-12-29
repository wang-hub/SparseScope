#!/bin/bash
# W5：跨模型 × 跨任务的真实速度测试（dense PFA vs 本文 SFA）
#
#   bash p5_host.sh smoke     # 冒烟：只跑 7B、每任务 1 条
#   bash p5_host.sh all       # 全量：3 模型 × 3 任务 × 3 条（单进程跑完三模型）
#   bash p5_host.sh keep      # 只跑阶段 A（BRS 安装态，需 MODELS 覆盖）
#   bash p5_host.sh ttft      # 只跑阶段 B（SFA 安装态，需 MODELS/OUT 覆盖）
#   bash p5_host.sh restore   # 恢复 BRS 安装态
#
# 分阶段入口是给「逐模型独立进程」编排用的：一个进程只加载一个模型，
# 避免 14B/7B/8B 权重在同一进程内累积（310P 上被 kill 的进程会短期滞留显存）。
#
# 安装态互斥（BRS 与 SFA 会互相覆盖），编排顺序：
#   BRS 安装态 → p5_keep（生成真实 prompt 的块表）
#   SFA 安装态 → p5_ttft（测 dense / 稀疏 TTFT）
#   结束恢复 BRS 安装态
#
# 可覆盖: MODELS N ITERS WARMUP L DENS OUT
set -u
ROOT=/home/HwHiAiUser/sparse_attn_p0
V=/root/p2_ascendc/install/vendors/customize
ACT="${1:-all}"
M3="/models/Qwen2.5-14B-Instruct,/models/Qwen2.5-7B-Instruct-hf,/models/DeepSeek-R1-Distill-Llama-8B"
M1="/models/Qwen2.5-7B-Instruct-hf"
ITERS="${ITERS:-2}"
WARMUP="${WARMUP:-1}"
L="${L:-16384}"
DENS="${DENS:-020}"
OUT="${OUT:-/root/p5_speed/ttft_all.json}"

exec > >(tee -a /tmp/p5_host.log) 2>&1
echo "=== p5_host start $(date '+%F %T') act=$ACT"

if [ "$ACT" = "smoke" ]; then
  MODELS="${MODELS:-$M1}"; N="${N:-1}"
elif [ -n "${MODELS:-}" ]; then
  N="${N:-3}"
else
  MODELS="$M3"; N="${N:-3}"
fi

copy_in() {
  docker exec mindie mkdir -p /root/p3_src >/dev/null 2>&1
  for f in speed/p5_keep.py speed/p5_ttft.py speed/p3_ttft_sfa.py common/p3_model_run.py operators/p3_brs.py operators/p3_sfa.py; do
    [ -f "$ROOT/scripts/$f" ] && docker cp "$ROOT/scripts/$f" "mindie:/root/p3_src/$(basename "$f")" >/dev/null
  done
  echo "[copy_in] done"
}

install_pkg() {
  local pkg=$1 hdr=$2
  docker exec mindie bash -lc "source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null; \
    bash $pkg --quiet --install-path=/root/p2_ascendc/install" >/tmp/inst.log 2>&1
  docker exec mindie test -f "$V/op_api/include/$hdr" && echo "[install] OK $hdr" || { echo "[install] FAIL $pkg"; tail -5 /tmp/inst.log; return 1; }
}

# TEP 控制 TBE 编译池规模。池有两条独立路径，两条都要压：
#   1) tbe/common/repository_manager/route.py 的 RouteServer：MAX_COMPILE_CORE_NUMBER（默认 8）
#   2) te_fusion/parallel_compilation.py：TE_PARALLEL_COMPILER（默认 8；设 0 会被当非法值回落成 8）
# 默认值合计 16 个 worker，每个约 3.3GB 设备内存，14B（模型 28GB）叠加后只剩 1-2GB，
# 前向会慢 2.6 倍。kernel 已缓存，压到 2 个足够。
py() {
  docker exec -e PYTHONUNBUFFERED=1 mindie bash -lc "source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null; \
    if [ -f /root/p2_ascendc/install/vendors/customize/bin/set_env.bash ]; then source /root/p2_ascendc/install/vendors/customize/bin/set_env.bash; fi; \
    cd /root/p3_src && MAX_COMPILE_CORE_NUMBER=${TEP:-8} TE_PARALLEL_COMPILER=${TEP:-8} python3 -u $*"
}

stage_keep() {
  echo "=== 阶段 A：块表生成（BRS 安装态）$(date '+%T') models=$MODELS n=$N"
  install_pkg /root/p2_ascendc/BlockRerankSelect/build_out/custom_opp_*.run aclnn_block_rerank_select.h || return 3
  py p5_keep.py --models "$MODELS" --L "$L" --dens "$DENS" --n "$N" --out-root /root/p5_speed || return 4
}

stage_ttft() {
  echo "=== 阶段 B：TTFT（SFA 安装态）$(date '+%T') models=$MODELS out=$OUT"
  install_pkg /root/p2_ascendc/SparseFlashAttn/build_out/custom_opp_*.run aclnn_sparse_flash_attn.h || return 5
  py p5_ttft.py --models "$MODELS" --L "$L" --keep-root /root/p5_speed \
     --iters "$ITERS" --warmup "$WARMUP" --out "$OUT" || return 6
}

case "$ACT" in
  smoke|all)
    copy_in || exit 2
    stage_keep || exit $?
    stage_ttft || exit $?
    echo "=== 恢复 BRS 安装态 $(date '+%T')"
    install_pkg /root/p2_ascendc/BlockRerankSelect/build_out/custom_opp_*.run aclnn_block_rerank_select.h || echo "[warn] 恢复失败，需手工处理"
    ;;
  keep)
    copy_in || exit 2
    stage_keep || exit $?
    ;;
  ttft)
    copy_in || exit 2
    stage_ttft || exit $?
    ;;
  restore)
    install_pkg /root/p2_ascendc/BlockRerankSelect/build_out/custom_opp_*.run aclnn_block_rerank_select.h || exit 7
    ;;
  *)
    echo "usage: $0 [smoke|all|keep|ttft|restore]"; exit 1 ;;
esac

echo "=== p5_host done $(date '+%F %T')"
