#!/bin/bash
# block_rerank_select 容器内自测：编译 aclnn 调用程序 -> 逐 case 生成输入/执行/对拍
# case 表: "L density cand_p kmin"
set -u
PROJ=${PROJ:-/root/p2_ascendc/BlockRerankSelect}
INSTALL=${INSTALL:-/root/p2_ascendc/install}
V=$INSTALL/vendors/customize
WORK=${WORK:-/root/p2_ascendc/brs_work}
CASES=${CFGS:-0,1,2,3}
TOL=${TOL:-2e-3}

source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null
export LD_LIBRARY_PATH="$V/op_api/lib:/usr/local/Ascend/ascend-toolkit/latest/lib64:${LD_LIBRARY_PATH:-}"
export ASCEND_CUSTOM_OPP_PATH="$V"

if [ ! -d "$V" ]; then echo "NO_INSTALL: $V"; exit 3; fi
if [ ! -f "$V/op_api/include/aclnn_block_rerank_select.h" ]; then
  echo "NO_HEADER: aclnn_block_rerank_select.h"; exit 3
fi

g++ -O2 /root/p2_src/block_rerank_select_main.cpp -o /root/p2_ascendc/brs_test \
  -I/usr/local/Ascend/ascend-toolkit/latest/include \
  -I"$V/op_api/include" \
  -L/usr/local/Ascend/ascend-toolkit/latest/lib64 -lascendcl -lnnopbase -lopapi \
  -L"$V/op_api/lib" -lcust_opapi 2>&1 | tail -20 || { echo TEST_BUILD_FAIL; exit 4; }
ls -l /root/p2_ascendc/brs_test

TABLE=(
  "2048 0.30 1.0 4"
  "2048 0.30 0.5 4"
  "8192 0.20 0.5 4"
  "16384 0.20 1.0 4"
)

mkdir -p "$WORK"
FAIL=0
for c in ${CASES//,/ }; do
  set -- ${TABLE[$c]}
  L=$1; DENS=$2; CP=$3; KMIN=$4
  echo "===== case $c: L=$L density=$DENS cand_p=$CP kmin=$KMIN ====="
  D=$WORK/case$c
  mkdir -p "$D"
  python3 /root/p2_src/p2_gen_brs_inputs.py --hq 28 --hkv 4 --L "$L" --D 128 \
    --density "$DENS" --kmin "$KMIN" --cand-p "$CP" --spread 1.0 --seed 0 --out "$D" \
    2>&1 | tail -3 || { echo "GEN_FAIL $c"; FAIL=1; continue; }
  BENCH=${BENCH:-0} /root/p2_ascendc/brs_test "$D/q.bin" "$D/k.bin" "$D/cand.bin" "$D/cfg.bin" \
    28 4 "$L" 128 "$D/keep.bin" "$D/score.bin"
  rc=$?
  if [ $rc -ne 0 ]; then echo "RUN_FAIL case=$c rc=$rc"; FAIL=1; continue; fi
  python3 /root/p2_src/p2_check_brs.py --dir "$D" --tol "$TOL" || FAIL=1
done
echo "===== BRS_TEST_DONE fail=$FAIL ====="
exit $FAIL
