#!/bin/bash
# CubeMm 容器内自测：编译 aclnn 调用程序 -> 跑 cfg 配方扫描
set -u
OP=${OP:-CubeMm}
PROJ=${PROJ:-/root/p2_ascendc/CubeMm}
INSTALL=${INSTALL:-/root/p2_ascendc/install}
V=$INSTALL/vendors/customize

source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null

if [ ! -d "$V" ]; then echo "NO_INSTALL: $V"; exit 3; fi

g++ -O2 /root/p2_src/cube_mm_main.cpp -o /root/p2_ascendc/cube_mm_test \
  -I/usr/local/Ascend/ascend-toolkit/latest/include \
  -I"$V/op_api/include" \
  -L/usr/local/Ascend/ascend-toolkit/latest/lib64 -lascendcl -lnnopbase -lopapi \
  -L"$V/op_api/lib" -lcust_opapi 2>&1 | tail -20 || { echo TEST_BUILD_FAIL; exit 4; }
ls -l /root/p2_ascendc/cube_mm_test

bash /root/p2_src/p2_sweep_cube.sh
