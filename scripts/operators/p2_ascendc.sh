#!/bin/bash
# P2.3 Ascend C 算子宿主侧驱动（在板端宿主机执行，所有实际动作走 docker exec mindie）
# 用法: bash p2_ascendc.sh [build|install|test|all]
set -u
STAMP=$(date +%Y%m%d_%H%M%S)
OUT=/home/HwHiAiUser/sparse_attn_p0/results/p2
mkdir -p "$OUT"
ACT=${1:-build}

copy_in() {
  docker exec mindie mkdir -p /root/p2_src >/dev/null 2>&1
  docker cp /home/HwHiAiUser/sparse_attn_p0/ascendc/op_host/block_score_select.cpp        mindie:/root/p2_src/block_score_select_host.cpp >/dev/null
  docker cp /home/HwHiAiUser/sparse_attn_p0/ascendc/op_kernel/block_score_select.cpp      mindie:/root/p2_src/block_score_select_kernel.cpp >/dev/null
  docker cp /home/HwHiAiUser/sparse_attn_p0/ascendc/op_host/block_score_select_tiling.h   mindie:/root/p2_src/ >/dev/null
  docker cp /home/HwHiAiUser/sparse_attn_p0/ascendc/test/bs_select_main.cpp               mindie:/root/p2_src/ >/dev/null
  docker cp /home/HwHiAiUser/sparse_attn_p0/scripts/operators/p2_ascendc_inner.sh                   mindie:/root/p2_src/ >/dev/null
  docker cp /home/HwHiAiUser/sparse_attn_p0/scripts/operators/p2_gen_bs_inputs.py                   mindie:/root/p2_src/ >/dev/null
  docker cp /home/HwHiAiUser/sparse_attn_p0/scripts/operators/p2_check_bs.py                        mindie:/root/p2_src/ >/dev/null
}

do_build() {
  copy_in
  docker exec mindie bash /root/p2_src/p2_ascendc_inner.sh
}

do_install() {
  docker exec mindie bash -lc '
    source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null
    cd /root/p2_ascendc/BlockScoreSelect || exit 1
    RUN=$(ls build_out/custom_opp_*.run | head -1)
    echo "install pkg: $RUN"
    bash "$RUN" --quiet --install-path=/root/p2_ascendc/install 2>&1 | tail -20
    echo "=== installed ==="
    ls /root/p2_ascendc/install/vendors/customize/op_api/include 2>/dev/null | head
    ls /root/p2_ascendc/install/vendors/customize/op_api/lib 2>/dev/null
  '
}

do_test() {
  copy_in
  docker exec mindie bash -lc '
    source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null
    set -u
    V=/root/p2_ascendc/install/vendors/customize
    if [ ! -d "$V" ]; then echo "NO_INSTALL"; exit 3; fi
    g++ -O2 /root/p2_src/bs_select_main.cpp -o /root/p2_ascendc/bs_select_test \
      -I/usr/local/Ascend/ascend-toolkit/latest/include \
      -I$V/op_api/include \
      -L/usr/local/Ascend/ascend-toolkit/latest/lib64 -lascendcl -lnnopbase -lopapi \
      -L$V/op_api/lib -lcust_opapi 2>&1 | tail -20 || exit 4
    ls -l /root/p2_ascendc/bs_select_test
  '
  RC=$?
  [ $RC -ne 0 ] && { echo "TEST_BUILD_FAIL rc=$RC"; return $RC; }

  for CASE in "2048 0.30 3.0 0 0" "8192 0.30 3.0 0 0" "16384 0.30 3.0 0 0" "2048 0.30 3.0 -6 6" "8192 0.30 3.0 -6 6"; do
    set -- $CASE
    L=$1; DENS=$2; SPR=$3; QS=$4; KS=$5
    echo "=== case L=$L density=$DENS spread=$SPR qshift=$QS kshift=$KS ==="
    docker exec mindie bash -lc "
      set -u
      D=/root/p2_ascendc/data_L${L}_q${QS}_k${KS}
      mkdir -p \$D
      python3 /root/p2_src/p2_gen_bs_inputs.py --hq 28 --hkv 4 --L $L --D 128 --density $DENS --spread $SPR --seed 0 --qshift $QS --kshift $KS --out \$D 2>&1 | tail -5
      source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null
      export LD_LIBRARY_PATH=/root/p2_ascendc/install/vendors/customize/op_api/lib:/usr/local/Ascend/ascend-toolkit/latest/lib64:\$LD_LIBRARY_PATH
      export ASCEND_CUSTOM_OPP_PATH=/root/p2_ascendc/install/vendors/customize
      cd \$D && timeout 300 /root/p2_ascendc/bs_select_test q.bin k.bin tau.bin 28 4 $L 128 keep.bin score.bin 2>&1 | tail -10
      python3 /root/p2_src/p2_check_bs.py --dir \$D --hq 28 --L $L 2>&1 | tail -30
    "
  done
}

echo "P2.3 ascendc | action=$ACT | $(date '+%F %T')"
case "$ACT" in
  build)   do_build ;;
  install) do_install ;;
  test)    do_test ;;
  all)     do_build && do_install && do_test ;;
  *) echo "unknown action $ACT"; exit 1 ;;
esac
