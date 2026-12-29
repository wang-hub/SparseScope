#!/bin/bash
# sparse_flash_attn 容器内自测：编译 aclnn 调用程序 -> 逐 case 生成输入/执行/对拍
set -u
PROJ=${PROJ:-/root/p2_ascendc/SparseFlashAttn}
INSTALL=${INSTALL:-/root/p2_ascendc/install}
V=$INSTALL/vendors/customize
WORK=${WORK:-/root/p2_ascendc/sfa_work}
CASES=${CFGS:-0,1,2,3}
TOL=${TOL:-5e-3}

source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null
export LD_LIBRARY_PATH="$V/op_api/lib:/usr/local/Ascend/ascend-toolkit/latest/lib64:${LD_LIBRARY_PATH:-}"
export ASCEND_CUSTOM_OPP_PATH="$V"

if [ ! -d "$V" ]; then echo "NO_INSTALL: $V"; exit 3; fi

g++ -O2 /root/p2_src/sparse_flash_attn_main.cpp -o /root/p2_ascendc/sfa_test \
  -I/usr/local/Ascend/ascend-toolkit/latest/include \
  -I"$V/op_api/include" \
  -L/usr/local/Ascend/ascend-toolkit/latest/lib64 -lascendcl -lnnopbase -lopapi \
  -L"$V/op_api/lib" -lcust_opapi 2>&1 | tail -20 || { echo TEST_BUILD_FAIL; exit 4; }
ls -l /root/p2_ascendc/sfa_test

mkdir -p "$WORK"
FAIL=0
for c in ${CASES//,/ }; do
  echo "===== case $c ====="
  python3 /root/p2_src/p2_sfa_case.py gen --case "$c" --dir "$WORK" || { echo "GEN_FAIL $c"; FAIL=1; continue; }
  read -r HQ HKV L DD CFG < "$WORK/meta.txt"
  /root/p2_ascendc/sfa_test "$WORK/q.bin" "$WORK/k.bin" "$WORK/v.bin" "$WORK/keep.bin" \
    "$WORK/mask.bin" "$WORK/cfg.bin" "$WORK/out.bin" "$HQ" "$HKV" "$L" "$DD"
  rc=$?
  if [ $rc -ne 0 ]; then echo "RUN_FAIL case=$c rc=$rc"; FAIL=1; continue; fi
  python3 /root/p2_src/p2_sfa_case.py check --case "$c" --dir "$WORK" --tol "$TOL" || FAIL=1
done
echo "===== SFA_TEST_DONE fail=$FAIL ====="
exit $FAIL
