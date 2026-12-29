#!/bin/bash
# P5-A 宿主侧驱动：PFA 四臂公平对照（宿主机执行，实际动作走 docker exec mindie）
#
# 为什么需要宿主侧包装：p5_pfa_fair_compare.py 依赖容器内的 torch_npu 与
# 已安装的自研算子（ASCEND_CUSTOM_OPP_PATH 指向容器内 /root/p2_ascendc/...），
# 宿主机上没有这套运行时，直接 python3 会 ImportError。
#
# 用法:
#   bash scripts/speed/p5_pfa_fair_host.sh            # dump 模式（用 R7 落盘的 Q/K/V）
#   MODE=synth bash scripts/speed/p5_pfa_fair_host.sh # 合成输入（无 dump 时的纯计时）
#
# 可覆盖: MODE LAYERS DENS WORK ITERS SFA_BIN OUT
#   MODE     dump | synth            默认 dump
#   LAYERS   逗号分隔层号            默认 0,4,9,13,18,22,27
#   DENS     密度标签                默认 010,020,030
#   WORK     dump 模式的数据目录      默认 /root/p2_e2e/L16384（synth 默认 /root/p5_synth）
#   ITERS    PFA 计时迭代数          默认 10
#   OUT      容器内 JSON 输出路径     默认 /root/p5_pfa_fair.json
#
# 前置：16K 的 [L,L] 掩码约 270 MB/张，A/B 两臂各一张，需先停 MindIE 释放设备内存：
#   bash scripts/common/mindie_stop.sh
#   bash scripts/speed/p5_pfa_fair_host.sh
#   bash scripts/common/mindie_start.sh
set -u
HOST_ROOT=/home/HwHiAiUser/sparse_attn_p0
MODE=${MODE:-dump}
LAYERS=${LAYERS:-0,4,9,13,18,22,27}
DENS=${DENS:-010,020,030}
ITERS=${ITERS:-10}
OUT=${OUT:-/root/p5_pfa_fair.json}
if [ "$MODE" = "dump" ]; then WORK=${WORK:-/root/p2_e2e/L16384}; else WORK=${WORK:-/root/p5_synth}; fi
SFA_BIN=${SFA_BIN:-/root/p2_ascendc/sfa_test}
V=/root/p2_ascendc/install/vendors/customize

copy_in() {
  docker exec mindie mkdir -p /root/p2_src >/dev/null 2>&1
  for f in speed/p5_pfa_fair_compare.py; do
    docker cp "$HOST_ROOT/scripts/$f" mindie:/root/p2_src/ >/dev/null || exit 2
  done
  docker cp "$HOST_ROOT/ascendc/test/sparse_flash_attn_main.cpp" mindie:/root/p2_src/ >/dev/null || exit 2
  echo "[copy_in] done"
}

install_sfa() {
  docker exec mindie bash -c "source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null; \
    cd /root/p2_ascendc/SparseFlashAttn || exit 1; \
    RUN=\$(ls build_out/custom_opp_*.run | head -1); \
    bash \"\$RUN\" --quiet --install-path=/root/p2_ascendc/install >/tmp/inst_sfa.log 2>&1; \
    ls $V/op_api/include/aclnn_sparse_flash_attn.h"
  [ $? -eq 0 ] || { echo "INSTALL_FAIL SparseFlashAttn（先跑 R5 构建安装包）"; exit 3; }
}

build_sfa_test() {
  docker exec mindie bash -c "source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null; \
    g++ -O2 /root/p2_src/sparse_flash_attn_main.cpp -o $SFA_BIN \
      -I/usr/local/Ascend/ascend-toolkit/latest/include -I$V/op_api/include \
      -L/usr/local/Ascend/ascend-toolkit/latest/lib64 -lascendcl -lnnopbase -lopapi \
      -L$V/op_api/lib -lcust_opapi"
  [ $? -eq 0 ] || { echo "BUILD_FAIL sfa_test"; exit 4; }
}

run_p5() {
  docker exec mindie bash -lc "source /usr/local/Ascend/ascend-toolkit/set_env.sh >/dev/null 2>&1; \
    export ASCEND_CUSTOM_OPP_PATH=$V; \
    export LD_LIBRARY_PATH=$V/op_api/lib:\$LD_LIBRARY_PATH; \
    python3 -u /root/p2_src/p5_pfa_fair_compare.py --mode '$MODE' \
      --work '$WORK' --layers '$LAYERS' --dens '$DENS' --iters $ITERS \
      --sfa-bin '$SFA_BIN' --out '$OUT'"
}

copy_in
install_sfa
build_sfa_test
run_p5 || exit 5

if [ "${OUT#/root/}" != "$OUT" ]; then
  docker cp "mindie:$OUT" "$HOST_ROOT/p5_pfa_fair.json" >/dev/null 2>&1 \
    && echo "[copy_out] -> $HOST_ROOT/p5_pfa_fair.json"
fi
echo "P5_DONE"
