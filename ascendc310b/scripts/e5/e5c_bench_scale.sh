#!/bin/bash
set +u
source /usr/local/Ascend80/ascend-toolkit/set_env.sh 2>/dev/null
set -u
V=/root/sfa/install_sfa/packages/vendors/customize
export LD_LIBRARY_PATH="$V/op_api/lib:/usr/local/Ascend80/ascend-toolkit/latest/lib64:${LD_LIBRARY_PATH:-}"
export ASCEND_CUSTOM_OPP_PATH="$V"
D=/root/e5c/case_l0_L4096_real
cd "$D" || exit 2
python3 - <<'PY'
import numpy as np
nb=32
ones=np.ones((12,nb,nb),np.float16)
tri=np.tril(np.ones((nb,nb),bool))
ones[:,~tri]=0
ones.tofile('keep_ones.bin')
# 极稀：只保 sink+对角
s=np.zeros((12,nb,nb),np.float16)
for i in range(nb):
    s[:,i,0]=1; s[:,i,i]=1
s.tofile('keep_diag.bin')
for f in ('keep_ones.bin','keep_diag.bin'):
    k=np.fromfile(f,np.float16).reshape(12,nb,nb)
    print(f,'kept',int(k.sum()),'dens',k.sum()/(12*nb*(nb+1)/2))
PY
echo "=== cfg0 keep_ones (全稠密) BENCH=20 ==="
BENCH=20 /root/sfa/sfa_test q.bin k.bin v.bin keep_ones.bin mask.bin cfg.bin out_ones.bin 12 2 4096 128
echo "=== cfg0 keep_diag (极稀) BENCH=20 ==="
BENCH=20 /root/sfa/sfa_test q.bin k.bin v.bin keep_diag.bin mask.bin cfg.bin out_diag.bin 12 2 4096 128
