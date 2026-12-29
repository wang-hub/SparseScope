#!/bin/bash
# C″：TTFT 稀疏侧 in-model 实测（只装 SFA，块表离线预生成）
#
# 两段必须分进程 + 分安装包（BlockRerankSelect 与 SparseFlashAttn 不能共存）：
#   1) 装 BRS -> dense prefill 逐层算 keep（kseg8 候选 + BRS 重排）落盘
#   2) 装 SFA -> 同一进程内测 dense TTFT 与 SFA 读表 TTFT
#
# 用法（宿主机）：
#   L=16384 DENS=020 ITERS=3 bash scripts/speed/run_ttft_sfa.sh
#   结束后 custom OPP 恢复为 BlockRerankSelect（文档基线态）
set -u
ROOT="${ROOT:-/home/HwHiAiUser/sparse_attn_p0}"
cd "$ROOT" || exit 2
L=${L:-16384}
DENS=${DENS:-020}
ITERS=${ITERS:-3}
WARMUP=${WARMUP:-1}
KEEP=${KEEP:-/root/p3/ttft_sfa}
TAG=${TAG:-}
SKIP_KEEP=${SKIP_KEEP:-0}      # 1 = 复用已有块表，只重跑 ttft 段
LOG=$ROOT/results/p3/ttft_sfa${TAG}_L${L}.log
mkdir -p "$ROOT/results/p3"

exec > >(tee "$LOG") 2>&1

echo "=== stop mindie $(date +%F_%T)"
bash scripts/common/mindie_stop.sh || true
sleep 8

docker exec mindie mkdir -p /root/p3_src "$KEEP"
for f in speed/p3_ttft_sfa.py operators/p3_sfa.py operators/p3_brs.py common/p3_model_run.py speed/ttft_sfa_inner.sh; do
  docker cp "scripts/$f" mindie:/root/p3_src/ || { echo "!! copy $f failed"; exit 2; }
done

RC_KEEP=0
if [ "$SKIP_KEEP" = "1" ]; then
  echo "=== [1/2] skip keep stage (reuse $KEEP) $(date +%F_%T)"
else
  echo "=== [1/2] install BlockRerankSelect $(date +%F_%T)"
  if ! bash scripts/operators/p2_op.sh BlockRerankSelect block_rerank_select install; then
    echo "!! install BlockRerankSelect failed"
    bash scripts/common/mindie_start.sh || true
    exit 1
  fi
  docker exec mindie bash -lc 'ls /root/p2_ascendc/install/vendors/customize/op_api/include | grep -i rerank' \
    || { echo "!! rerank header missing"; exit 1; }
  docker exec mindie bash -lc 'ls /root/p2_ascendc/install/vendors/customize/op_api/include | grep -i sparse' \
    && { echo "!! stale sparse header still present, install did not replace"; exit 1; } || true

  echo "=== stage keep $(date +%F_%T)"
  docker exec -e L="$L" -e DENS="$DENS" -e KEEP="$KEEP" -e TAG="$TAG" \
    mindie bash /root/p3_src/ttft_sfa_inner.sh keep
  RC_KEEP=$?
  echo "stage keep rc=$RC_KEEP"
  if [ "$RC_KEEP" -ne 0 ]; then
    echo "!! stage keep failed"
    bash scripts/common/mindie_start.sh || true
    exit 1
  fi
fi

echo "=== [2/2] install SparseFlashAttn $(date +%F_%T)"
if ! bash scripts/operators/p2_op.sh SparseFlashAttn sparse_flash_attn install; then
  echo "!! install SparseFlashAttn failed"
  bash scripts/operators/p2_op.sh BlockRerankSelect block_rerank_select install >/dev/null 2>&1 || true
  bash scripts/common/mindie_start.sh || true
  exit 1
fi
docker exec mindie bash -lc 'ls /root/p2_ascendc/install/vendors/customize/op_api/include | grep -i sparse' \
  || { echo "!! sparse header missing"; exit 1; }
docker exec mindie bash -lc 'ls /root/p2_ascendc/install/vendors/customize/op_api/include | grep -i rerank' \
  && { echo "!! stale rerank header still present, install did not replace"; exit 1; } || true

echo "=== stage ttft $(date +%F_%T)"
docker exec -e L="$L" -e DENS="$DENS" -e KEEP="$KEEP" -e TAG="$TAG" \
  -e ITERS="$ITERS" -e WARMUP="$WARMUP" \
  mindie bash /root/p3_src/ttft_sfa_inner.sh ttft
RC_TTFT=$?
echo "stage ttft rc=$RC_TTFT"

echo "=== fetch results $(date +%F_%T)"
docker cp "mindie:$KEEP/." "$ROOT/results/p3/ttft_sfa${TAG}_artifacts/" 2>/dev/null \
  && echo "[copy_out] keep + json"

echo "=== restore BlockRerankSelect + start mindie $(date +%F_%T)"
bash scripts/operators/p2_op.sh BlockRerankSelect block_rerank_select install >/dev/null 2>&1 || true
bash scripts/common/mindie_start.sh || true
echo "TTFT_SFA_DONE $(date +%F_%T) rc_keep=$RC_KEEP rc_ttft=$RC_TTFT"
[ "$RC_TTFT" -eq 0 ] || exit 1
