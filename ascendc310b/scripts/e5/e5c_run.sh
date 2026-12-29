#!/bin/bash
# E5-c 板端执行体：在当前用例目录内跑自研 SFA（cfg=0 稀疏）
set +u
source /usr/local/Ascend80/ascend-toolkit/set_env.sh 2>/dev/null
set -u
V=/root/sfa/install_sfa/packages/vendors/customize
export LD_LIBRARY_PATH="$V/op_api/lib:/usr/local/Ascend80/ascend-toolkit/latest/lib64:${LD_LIBRARY_PATH:-}"
export ASCEND_CUSTOM_OPP_PATH="$V"
read -r HQ HKV L DD CFG < meta.txt
echo "case: Hq=$HQ Hkv=$HKV L=$L D=$DD cfg=$CFG dir=$(pwd)"
KEEP=${KEEP:-keep.bin}
OUT=${OUT:-out.bin}
BENCH=${BENCH:-5} /root/sfa/sfa_test q.bin k.bin v.bin "$KEEP" mask.bin cfg.bin "$OUT" "$HQ" "$HKV" "$L" "$DD"
rc=$?
echo "SFA_RC=$rc"
exit $rc
