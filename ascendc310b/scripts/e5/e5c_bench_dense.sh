#!/bin/bash
set +u
source /usr/local/Ascend80/ascend-toolkit/set_env.sh 2>/dev/null
set -u
V=/root/sfa/install_sfa/packages/vendors/customize
export LD_LIBRARY_PATH="$V/op_api/lib:/usr/local/Ascend80/ascend-toolkit/latest/lib64:${LD_LIBRARY_PATH:-}"
export ASCEND_CUSTOM_OPP_PATH="$V"
D=/root/e5c/case_l0_L4096_real
cd "$D" || exit 2
python3 -c "import numpy as np; np.array([1],np.int32).tofile('cfg1.bin')"
echo "=== sparse cfg=0 BENCH=20 ==="
BENCH=20 /root/sfa/sfa_test q.bin k.bin v.bin keep.bin mask.bin cfg.bin out.bin 12 2 4096 128
echo "=== dense cfg=1 BENCH=20 ==="
BENCH=20 /root/sfa/sfa_test q.bin k.bin v.bin keep.bin mask.bin cfg1.bin out_dense.bin 12 2 4096 128
echo "=== keep density from file ==="
python3 -c "import numpy as np; k=np.fromfile('keep.bin',np.float16).reshape(12,32,32); print('kept',int(k.sum()),'dens',k.sum()/ (12*32*33/2))"
