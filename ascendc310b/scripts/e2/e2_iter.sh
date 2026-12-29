set +u
source /usr/local/Ascend80/ascend-toolkit/set_env.sh >/dev/null 2>&1
export HI_PYTHON=python3
export SFA_TILING_LIB=/root/sfa/proj_ai_core-ascend310b1/build_out80/op_host/libcust_opmaster_rt2.0.so
export PYTHONPATH=/root/sfa/pyshim:${PYTHONPATH:-}
P=/root/sfa/proj_ai_core-ascend310b1
B=$P/build_out80
mkdir -p $B/op_kernel/binary/ascend310b/src $B/op_kernel/binary/ascend310b/bin
cp -f $P/op_kernel/*.* $B/op_kernel/binary/ascend310b/src/
cd $B
echo "=== build kernel binary ==="
cmake --build . --target binary -j4 > /tmp/kbin.log 2>&1
echo "[build rc=$?]"
grep -nE "error:|fatal error|assert" /tmp/kbin.log | head -20
tail -4 /tmp/kbin.log

V=/root/sfa/install_sfa/packages/vendors/customize
KD=$V/op_impl/ai_core/tbe/kernel/ascend310b/sparse_flash_attention
echo "=== built artifact ==="
ls -l $B/op_kernel/binary/ascend310b/bin/sparse_flash_attention/ 2>/dev/null
echo "=== install kernel ==="
cp -f $B/op_kernel/binary/ascend310b/bin/sparse_flash_attention/*.o $KD/ 2>/dev/null
cp -f $B/op_kernel/binary/ascend310b/bin/sparse_flash_attention/*.json $KD/ 2>/dev/null
ls -l $KD/

export LD_LIBRARY_PATH="$V/op_api/lib:/usr/local/Ascend80/ascend-toolkit/latest/lib64:${LD_LIBRARY_PATH:-}"
export ASCEND_CUSTOM_OPP_PATH="$V"
W=/root/sfa/work_cases
CASES="${*:-0 1}"
for C in $CASES; do
  D=$W/case$C
  echo "################ case $C ################"
  rm -rf $D; mkdir -p $D
  python3 /root/sfa/src/p2_sfa_case.py gen --case $C --dir $D > /tmp/gen_$C.log 2>&1
  if [ $? -ne 0 ]; then echo "GEN FAIL $C"; tail -5 /tmp/gen_$C.log; continue; fi
  read -r HQ HKV L DD CFG < $D/meta.txt
  timeout 180 /root/sfa/sfa_test $D/q.bin $D/k.bin $D/v.bin $D/keep.bin \
    $D/mask.bin $D/cfg.bin $D/out.bin $HQ $HKV $L $DD > /tmp/run_$C.log 2>&1
  echo "run_rc=$?  meta: Hq=$HQ Hkv=$HKV L=$L D=$DD cfg=$CFG"
  tail -2 /tmp/run_$C.log
  python3 /root/sfa/src/p2_sfa_case.py check --case $C --dir $D
  echo
done
echo "=== E2_ITER_DONE ==="
