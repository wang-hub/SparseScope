#!/bin/bash
# 同一输入跑两次，比较输出是否一致（判断是否 race）
set -u
INSTALL=${INSTALL:-/root/p2_ascendc/install}
docker exec -e INSTALL="$INSTALL" mindie bash -lc '
source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null
V=$INSTALL/vendors/customize
export LD_LIBRARY_PATH=$V/op_api/lib:/usr/local/Ascend/ascend-toolkit/latest/lib64:$LD_LIBRARY_PATH
export ASCEND_CUSTOM_OPP_PATH=$V
W=/root/p2_ascendc/sfa_work
read -r HQ HKV L DD CFG < $W/meta.txt
cd $W
for k in 1 2 3; do
  /root/p2_ascendc/sfa_test q.bin k.bin v.bin keep.bin mask.bin cfg.bin out$k.bin $HQ $HKV $L $DD > /dev/null 2>&1
  echo "run$k rc=$? md5=$(md5sum out$k.bin | cut -d\  -f1)"
done
python3 - <<PY
import numpy as np
a=[np.fromfile("/root/p2_ascendc/sfa_work/out%d.bin"%i,dtype=np.float16) for i in (1,2,3)]
ref=np.fromfile("/root/p2_ascendc/sfa_work/ref.bin",dtype=np.float32)
for i in (1,2):
    d=np.abs(a[i].astype(np.float32)-a[0].astype(np.float32))
    print("run%d vs run1: maxdiff %.4f ndiff %d"%(i+1,d.max(),(d>0).sum()))
for i in (0,1,2):
    d=np.abs(a[i].astype(np.float32)-ref)
    print("run%d vs ref: maxabs %.4f meanabs %.6f"%(i+1,d.max(),d.mean()))
PY
'
