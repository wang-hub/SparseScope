#!/bin/bash
# 对指定 case 做 BENCH 计时（容器内执行 aclnn 调用程序）
set -u
INSTALL=${INSTALL:-/root/p2_ascendc/install}
CASE=${CASE:-7}
ITERS=${ITERS:-5}
docker exec -e INSTALL="$INSTALL" -e CASE="$CASE" -e ITERS="$ITERS" mindie bash -lc '
source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null
V=$INSTALL/vendors/customize
export LD_LIBRARY_PATH=$V/op_api/lib:/usr/local/Ascend/ascend-toolkit/latest/lib64:$LD_LIBRARY_PATH
export ASCEND_CUSTOM_OPP_PATH=$V
W=/root/p2_ascendc/sfa_work
cd /root/p2_src
python3 p2_sfa_case.py gen --case $CASE --dir $W >/dev/null || exit 2
read -r HQ HKV L DD CFG < $W/meta.txt
echo "case=$CASE Hq=$HQ Hkv=$HKV L=$L cfg=$CFG iters=$ITERS"
BENCH=$ITERS /root/p2_ascendc/sfa_test $W/q.bin $W/k.bin $W/v.bin $W/keep.bin $W/mask.bin $W/cfg.bin $W/out.bin $HQ $HKV $L $DD
'
