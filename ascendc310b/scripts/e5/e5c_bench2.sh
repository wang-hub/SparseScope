#!/bin/bash
set +u
source /usr/local/Ascend80/ascend-toolkit/set_env.sh 2>/dev/null
set -u
V=/root/sfa/install_sfa/packages/vendors/customize
export LD_LIBRARY_PATH="$V/op_api/lib:/usr/local/Ascend80/ascend-toolkit/latest/lib64:${LD_LIBRARY_PATH:-}"
export ASCEND_CUSTOM_OPP_PATH="$V"
D=/root/e5c/case_l0_L4096_real
cd "$D" || exit 2
echo "=== real keep (dens0.225) L4096 Hq12 warm1 iters10 ==="
/root/sfa/sfa_bench q.bin k.bin v.bin keep.bin mask.bin cfg.bin out_bench.bin 12 2 4096 128 1 10
echo "=== keep_ones (dens1.0) ==="
/root/sfa/sfa_bench q.bin k.bin v.bin keep_ones.bin mask.bin cfg.bin out_bench_ones.bin 12 2 4096 128 1 10
echo "=== keep_diag (dens0.119) ==="
/root/sfa/sfa_bench q.bin k.bin v.bin keep_diag.bin mask.bin cfg.bin out_bench_diag.bin 12 2 4096 128 1 10
