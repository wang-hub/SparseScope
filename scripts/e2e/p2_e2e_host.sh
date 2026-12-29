#!/bin/bash
# P2.4 端到端评估宿主侧驱动（板端宿主机执行，实际动作走 docker exec mindie）
#
# 用法:
#   bash p2_e2e_host.sh smoke    # 合成数据 28head x 16K 链路冒烟（含两阶段切换安装）
#   bash p2_e2e_host.sh dump     # 真实模型导出 Q/K/V（16K）
#   bash p2_e2e_host.sh select   # 装 BlockScoreSelect，生成 keep（+计时）
#   bash p2_e2e_host.sh fa       # 装 SparseFlashAttn，跑稀疏 FA + 精度指标（+计时）
#   bash p2_e2e_host.sh all      # select + fa
#
# 可覆盖: LAYERS DENS WORK BENCH OFFSET CORPUS
set -u
ACT=${1:-smoke}
HOST_ROOT=/home/HwHiAiUser/sparse_attn_p0
LAYERS=${LAYERS:-0,4,9,13,18,22,27}
DENS=${DENS:-010,020,030}
WORK=${WORK:-/root/p2_e2e/L16384}
SEQ_LEN=${SEQ_LEN:-16384}
TAU_DIR=${TAU_DIR:-/root/tau_calib}
BENCH=${BENCH:-0}
OFFSET=${OFFSET:-0}
CORPUS=${CORPUS:-docs}

copy_in() {
  docker exec mindie mkdir -p /root/p2_src >/dev/null 2>&1
  for f in e2e/p2_e2e_dump.py e2e/p2_e2e_eval.py e2e/p2_e2e_gen.py e2e/p2_e2e_run.sh e2e/p2_e2e_merge.py calibration/p2_tau_calib.py; do
    docker cp "$HOST_ROOT/scripts/$f" mindie:/root/p2_src/ >/dev/null || exit 2
  done
  docker cp "$HOST_ROOT/ascendc/test/bs_select_main.cpp" mindie:/root/p2_src/ >/dev/null
  docker cp "$HOST_ROOT/ascendc/test/sparse_flash_attn_main.cpp" mindie:/root/p2_src/ >/dev/null
  echo "[copy_in] done"
}

install_op() {
  local proj=$1 hdr=$2
  docker exec mindie bash -c "source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null; \
    cd /root/p2_ascendc/$proj || exit 1; \
    RUN=\$(ls build_out/custom_opp_*.run | head -1); \
    bash \"\$RUN\" --quiet --install-path=/root/p2_ascendc/install >/tmp/inst.log 2>&1; \
    ls /root/p2_ascendc/install/vendors/customize/op_api/include/$hdr"
  [ $? -eq 0 ] || { echo "INSTALL_FAIL $proj"; exit 3; }
}

run_phase() {
  local phase=$1
  docker exec -e PHASE="$phase" -e LAYERS="$LAYERS" -e DENS="$DENS" -e WORK="$WORK" \
    -e SEQ_LEN="$SEQ_LEN" -e TAU_DIR="$TAU_DIR" \
    -e BENCH="$BENCH" -e KDENSE="${KDENSE:-0}" mindie bash /root/p2_src/p2_e2e_run.sh
}

do_select() {
  copy_in
  install_op BlockScoreSelect aclnn_block_score_select.h
  run_phase select
}

do_fa() {
  copy_in
  install_op SparseFlashAttn aclnn_sparse_flash_attn.h
  run_phase fa
}

case "$ACT" in
  smoke)
    copy_in
    docker exec mindie mkdir -p /root/p2_e2e/smoke/layer00
    docker exec mindie python3 /root/p2_src/p2_e2e_gen.py --out /root/p2_e2e/smoke/layer00 \
      --Hq 28 --Hkv 4 --L 16384 --D 128 --spread 3.0 --seed 0 || exit 3
    LAYERS=00 DENS=030 WORK=/root/p2_e2e/smoke BENCH=10 do_select
    LAYERS=00 DENS=030 WORK=/root/p2_e2e/smoke BENCH=5 do_fa
    ;;
  dump)
    copy_in
    docker exec mindie bash -c "source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null; \
      python3 /root/p2_src/p2_e2e_dump.py --L $SEQ_LEN --layers '$LAYERS' \
      --corpus '$CORPUS' --offset $OFFSET --out '$WORK'"
    ;;
  select) do_select ;;
  fa)     do_fa ;;
  all)    do_select && do_fa ;;
  *)
    echo "usage: $0 [smoke|dump|select|fa|all]"; exit 1 ;;
esac
