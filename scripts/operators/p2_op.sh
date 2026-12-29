#!/bin/bash
# P2.3 通用 Ascend C 自定义算子驱动（宿主侧，实际动作走 docker exec mindie）
#
# 用法: bash p2_op.sh <OpName> <snake_name> [build|install|test|all]
#   例: bash p2_op.sh CubeMm cube_mm all
#       bash p2_op.sh SparseFlashAttn sparse_flash_attn all
#
# 约定（源码需放在 ascendc/ 下同名 snake 路径）：
#   ascendc/op_host/<snake>.cpp          -> 容器 /root/p2_src/<snake>_host.cpp
#   ascendc/op_host/<snake>_tiling.h     -> 容器 /root/p2_src/            (可选)
#   ascendc/op_kernel/<snake>.cpp        -> 容器 /root/p2_src/<snake>_kernel.cpp
#   ascendc/test/<snake>_main.cpp        -> 容器 /root/p2_src/            (可选)
#   scripts/operators/p2_test_<snake>.sh -> 容器 /root/p2_src/            (可选，容器内自测脚本)
set -u
OP=${1:?OpName}
SNAKE=${2:?snake_name}
ACT=${3:-all}
STAMP=$(date +%Y%m%d_%H%M%S)
HOST_ROOT=/home/HwHiAiUser/sparse_attn_p0
SRC=$HOST_ROOT/ascendc
PROJ=/root/p2_ascendc/$OP
INSTALL=/root/p2_ascendc/install

echo "P2.3 op=$OP snake=$SNAKE action=$ACT $(date '+%F %T')"

copy_in() {
  docker exec mindie mkdir -p /root/p2_src >/dev/null 2>&1
  [ -f "$SRC/op_host/$SNAKE.cpp" ]        && docker cp "$SRC/op_host/$SNAKE.cpp"        mindie:/root/p2_src/${SNAKE}_host.cpp
  [ -f "$SRC/op_host/${SNAKE}_tiling.h" ] && docker cp "$SRC/op_host/${SNAKE}_tiling.h" mindie:/root/p2_src/
  [ -f "$SRC/op_kernel/$SNAKE.cpp" ]      && docker cp "$SRC/op_kernel/$SNAKE.cpp"      mindie:/root/p2_src/${SNAKE}_kernel.cpp
  [ -f "$SRC/test/${SNAKE}_main.cpp" ]    && docker cp "$SRC/test/${SNAKE}_main.cpp"    mindie:/root/p2_src/
  test_sh=$(find "$HOST_ROOT/scripts" -type f -name "p2_test_${SNAKE}.sh" | head -1)
  [ -n "$test_sh" ] && docker cp "$test_sh" mindie:/root/p2_src/
  for py in $(find "$HOST_ROOT/scripts" -type f -name 'p2_*.py'); do
    docker cp "$py" mindie:/root/p2_src/ >/dev/null
  done
  for sh in $(find "$HOST_ROOT/scripts" -type f -name 'p2_*.sh'); do
    docker cp "$sh" mindie:/root/p2_src/ >/dev/null
  done
  echo "[copy_in] done"
}

do_build() {
  copy_in
  docker exec -e OP="$OP" -e SNAKE="$SNAKE" -e DST="$PROJ" -e SRC=/root/p2_src \
    mindie bash /root/p2_src/p2_op_inner.sh
}

do_install() {
  docker exec mindie bash -lc "
    source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null
    cd $PROJ || exit 1
    RUN=\$(ls build_out/custom_opp_*.run | head -1)
    echo \"install pkg: \$RUN\"
    bash \"\$RUN\" --quiet --install-path=$INSTALL 2>&1 | tail -20
    echo '=== installed ==='
    ls $INSTALL/vendors/customize/op_api/lib
  "
}

do_test() {
  docker exec -e OP="$OP" -e SNAKE="$SNAKE" -e PROJ="$PROJ" -e INSTALL="$INSTALL" \
    -e CFGS="${CFGS:-}" -e VERBOSE="${VERBOSE:-}" \
    mindie bash /root/p2_src/p2_test_$SNAKE.sh
}

case "$ACT" in
  build)   do_build ;;
  install) do_install ;;
  test)    copy_in; do_test ;;
  all)     do_build && do_install && do_test ;;
  *) echo "unknown action $ACT"; exit 1 ;;
esac
