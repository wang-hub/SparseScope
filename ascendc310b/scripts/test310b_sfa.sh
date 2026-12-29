set +u
source /usr/local/Ascend80/ascend-toolkit/set_env.sh 2>/dev/null
set -u
V=/root/sfa/install_sfa/packages/vendors/customize
WORK=/root/sfa/sfa_work
SRC=/root/sfa/src
export LD_LIBRARY_PATH="$V/op_api/lib:/usr/local/Ascend80/ascend-toolkit/latest/lib64:${LD_LIBRARY_PATH:-}"
export ASCEND_CUSTOM_OPP_PATH="$V"

echo "=== op_api lib ==="
ls -l "$V/op_api/lib"
echo "=== kernel bin ==="
find "$V/op_impl/ai_core/tbe/kernel" -name '*.json' 2>/dev/null | head -5

echo "=== compile test main ==="
g++ -O2 $SRC/sparse_flash_attention_main.cpp -o /root/sfa/sfa_test \
  -I/usr/local/Ascend80/ascend-toolkit/latest/include \
  -I"$V/op_api/include" \
  -L/usr/local/Ascend80/ascend-toolkit/latest/lib64 -lascendcl -lnnopbase -lopapi \
  -L"$V/op_api/lib" -lcust_opapi 2>&1 | tail -20 || { echo TEST_BUILD_FAIL; exit 4; }
ls -l /root/sfa/sfa_test || exit 4

mkdir -p "$WORK"
FAIL=0
CASES=${CASES:-0,1,2,3}
for c in ${CASES//,/ }; do
  echo "===== case $c ====="
  python3 $SRC/p2_sfa_case.py gen --case "$c" --dir "$WORK" || { echo "GEN_FAIL $c"; FAIL=1; continue; }
  read -r HQ HKV L DD CFG < "$WORK/meta.txt"
  /root/sfa/sfa_test "$WORK/q.bin" "$WORK/k.bin" "$WORK/v.bin" "$WORK/keep.bin" \
    "$WORK/mask.bin" "$WORK/cfg.bin" "$WORK/out.bin" "$HQ" "$HKV" "$L" "$DD"
  rc=$?
  if [ $rc -ne 0 ]; then echo "RUN_FAIL case=$c rc=$rc"; FAIL=1; continue; fi
  python3 $SRC/p2_sfa_case.py check --case "$c" --dir "$WORK" --tol "${TOL:-5e-3}" || FAIL=1
done
echo "===== SFA310B_TEST_DONE fail=$FAIL ====="
exit $FAIL
