#!/bin/bash
# P2.3 Ascend C 算子：容器内构建脚本（由 p2_ascendc.sh 通过 docker exec 调用）
# 复用 /root/ascendc_test/AddCustom 的 msopgen 工程骨架（cmake/脚本齐全），
# 只替换 op_host / op_kernel 源码，避免每次重新生成工程。
set -u
SRC=${SRC:-/root/p2_src}
DST=${DST:-/root/p2_ascendc/BlockScoreSelect}
TPL=${TPL:-/root/ascendc_test/AddCustom}
INSTALL=${INSTALL:-/root/p2_ascendc/install}

mkdir -p "$DST/op_host" "$DST/op_kernel"
for f in CMakeLists.txt CMakePresets.json build.sh cmake framework scripts; do
  if [ ! -e "$DST/$f" ]; then cp -r "$TPL/$f" "$DST/"; fi
done
for f in op_host/CMakeLists.txt op_kernel/CMakeLists.txt; do
  if [ ! -e "$DST/$f" ]; then cp "$TPL/$f" "$DST/$f"; fi
done

rm -f "$DST/op_host"/*.cpp "$DST/op_host"/*.h "$DST/op_kernel"/*.cpp
cp "$SRC/block_score_select_host.cpp"   "$DST/op_host/block_score_select.cpp"
cp "$SRC/block_score_select_tiling.h"   "$DST/op_host/"
cp "$SRC/block_score_select_kernel.cpp" "$DST/op_kernel/block_score_select.cpp"

source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null
cd "$DST" || exit 1
echo "=== build start: $(date +%H:%M:%S) ==="
bash build.sh 2>&1 | tail -60
echo "=== build end rc=${PIPESTATUS[0]} ==="
ls -l build_out/*.run 2>/dev/null
