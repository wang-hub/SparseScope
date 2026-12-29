#!/bin/bash
# v2 kernel 单元验证：8 用例对拍 + 三次运行确定性 + case7 计时
set -u
source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null
V=/root/p2_ascendc/install/vendors/customize
export LD_LIBRARY_PATH=$V/op_api/lib:/usr/local/Ascend/ascend-toolkit/latest/lib64:${LD_LIBRARY_PATH:-}
export ASCEND_CUSTOM_OPP_PATH=$V
W=/root/p2_ascendc/sfa_work
cd /root/p2_src || exit 2

for c in 0 1 2 3 4 5 6 7; do
  python3 p2_sfa_case.py gen --case $c --dir $W >/dev/null || { echo "GEN_FAIL $c"; continue; }
  read -r HQ HKV L DD CFG < $W/meta.txt
  /root/p2_ascendc/sfa_test $W/q.bin $W/k.bin $W/v.bin $W/keep.bin $W/mask.bin $W/cfg.bin $W/out.bin $HQ $HKV $L $DD >/dev/null 2>&1
  rc=$?
  res=$(python3 p2_sfa_case.py check --case $c --dir $W | tr -d '\n ')
  echo "CASE $c rc=$rc $res"
done

echo "=== determinism case7 ==="
python3 p2_sfa_case.py gen --case 7 --dir $W >/dev/null
read -r HQ HKV L DD CFG < $W/meta.txt
for k in 1 2 3; do
  /root/p2_ascendc/sfa_test $W/q.bin $W/k.bin $W/v.bin $W/keep.bin $W/mask.bin $W/cfg.bin $W/out$k.bin $HQ $HKV $L $DD >/dev/null 2>&1
  echo "run$k rc=$? md5=$(md5sum $W/out$k.bin | cut -d' ' -f1)"
done

echo "=== bench case7 ==="
BENCH=5 /root/p2_ascendc/sfa_test $W/q.bin $W/k.bin $W/v.bin $W/keep.bin $W/mask.bin $W/cfg.bin $W/out.bin $HQ $HKV $L $DD 2>&1 | grep -E 'bench'
echo DONE
