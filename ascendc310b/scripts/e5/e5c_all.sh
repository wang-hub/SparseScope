#!/bin/bash
# E5-c 单层完整执行：真实/随机 keep 的正确性 + 计时
set +u
source /usr/local/Ascend80/ascend-toolkit/set_env.sh 2>/dev/null
set -u
V=/root/sfa/install_sfa/packages/vendors/customize
export LD_LIBRARY_PATH="$V/op_api/lib:/usr/local/Ascend80/ascend-toolkit/latest/lib64:${LD_LIBRARY_PATH:-}"
export ASCEND_CUSTOM_OPP_PATH="$V"
read -r HQ HKV L DD CFG < meta.txt
echo "case Hq=$HQ Hkv=$HKV L=$L D=$DD cfg=$CFG dir=$(pwd)"
echo "=== [real] correctness ==="
/root/sfa/sfa_test q.bin k.bin v.bin keep.bin mask.bin cfg.bin out.bin "$HQ" "$HKV" "$L" "$DD"
echo "=== [rand] correctness ==="
/root/sfa/sfa_test q.bin k.bin v.bin keep_rand.bin mask.bin cfg.bin out_rand.bin "$HQ" "$HKV" "$L" "$DD"
echo "=== [real] bench ==="
/root/sfa/sfa_bench q.bin k.bin v.bin keep.bin mask.bin cfg.bin /tmp/_ob.bin "$HQ" "$HKV" "$L" "$DD" 1 5
echo "=== [rand] bench ==="
/root/sfa/sfa_bench q.bin k.bin v.bin keep_rand.bin mask.bin cfg.bin /tmp/_ob.bin "$HQ" "$HKV" "$L" "$DD" 1 5
