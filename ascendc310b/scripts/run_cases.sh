set +u
source /usr/local/Ascend80/ascend-toolkit/set_env.sh >/dev/null 2>&1
V=/root/sfa/install_sfa/packages/vendors/customize
export LD_LIBRARY_PATH="$V/op_api/lib:/usr/local/Ascend80/ascend-toolkit/latest/lib64:${LD_LIBRARY_PATH:-}"
export ASCEND_CUSTOM_OPP_PATH="$V"
W=/root/sfa/work_cases
CASES="${*:-0 1 2 3}"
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
  tail -3 /tmp/run_$C.log
  python3 /root/sfa/src/p2_sfa_case.py check --case $C --dir $D
  echo
done
