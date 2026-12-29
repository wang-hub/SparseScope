#!/bin/bash
set +u
source /usr/local/Ascend80/ascend-toolkit/set_env.sh 2>/dev/null
set -u
V=/root/sfa/install_sfa/packages/vendors/customize
export LD_LIBRARY_PATH="$V/op_api/lib:/usr/local/Ascend80/ascend-toolkit/latest/lib64:${LD_LIBRARY_PATH:-}"
export ASCEND_CUSTOM_OPP_PATH="$V"
D=/root/e5c/case_l0_L4096_real
cd "$D" || exit 2
echo "=== real keep bench ==="
/root/sfa/sfa_bench q.bin k.bin v.bin keep.bin mask.bin cfg.bin out_b_real.bin 12 2 4096 128 1 5
echo "=== rand keep bench ==="
/root/sfa/sfa_bench q.bin k.bin v.bin keep_rand.bin mask.bin cfg.bin out_b_rand.bin 12 2 4096 128 1 5
ls -l out_b_real.bin out_b_rand.bin
