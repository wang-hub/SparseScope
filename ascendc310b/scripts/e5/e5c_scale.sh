#!/bin/bash
set +u
source /usr/local/Ascend80/ascend-toolkit/set_env.sh 2>/dev/null
set -u
V=/root/sfa/install_sfa/packages/vendors/customize
export LD_LIBRARY_PATH="$V/op_api/lib:/usr/local/Ascend80/ascend-toolkit/latest/lib64:${LD_LIBRARY_PATH:-}"
export ASCEND_CUSTOM_OPP_PATH="$V"
W=/root/e5c/scale
mkdir -p "$W"
cd "$W" || exit 2

python3 - <<'PY'
import numpy as np
B,D=128,128
rng=np.random.default_rng(7)
m=np.where(np.arange(B)[:,None]>=np.arange(B)[None,:],0.0,-3.0e38).astype(np.float32)
m.tofile('mask.bin')
np.array([0],np.int32).tofile('cfg0.bin')
np.array([1],np.int32).tofile('cfg1.bin')
Hq,Hkv=12,2
for L in (4096,8192,16384):
    nb=L//B
    q=(rng.standard_normal((Hq,L,D))*0.088).astype(np.float16)
    k=(rng.standard_normal((Hkv,L,D))*0.088).astype(np.float16)
    v=rng.standard_normal((Hkv,L,D)).astype(np.float16)
    q.tofile('q_%d.bin'%L); k.tofile('k_%d.bin'%L); v.tofile('v_%d.bin'%L)
    tri=np.tril(np.ones((nb,nb),np.float16))
    ones=np.broadcast_to(tri,(Hq,nb,nb)).copy(); ones.tofile('keep_full_%d.bin'%L)
    sp=np.zeros((Hq,nb,nb),np.float16)
    for i in range(nb):
        js=[j for j in range(i+1) if (j==0 or j==i or (j*7+i*13)%5==0)]
        sp[:,i,js]=1
    sp.tofile('keep_sp_%d.bin'%L)
    print('L',L,'full_kept',int(ones.sum()),'sp_kept',int(sp.sum()),'sp_dens',float(sp.sum())/(Hq*nb*(nb+1)/2))
PY

for L in 4096 8192 16384; do
  for T in full sp; do
    echo "=== L=$L keep=$T cfg0 BENCH=10 ==="
    BENCH=10 /root/sfa/sfa_test "q_$L.bin" "k_$L.bin" "v_$L.bin" "keep_${T}_$L.bin" mask.bin cfg0.bin "out_${T}_$L.bin" 12 2 "$L" 128 2>&1 | grep -E "bench|OK|FAIL|rc="
  done
  echo "=== L=$L cfg1 dense BENCH=10 ==="
  BENCH=10 /root/sfa/sfa_test "q_$L.bin" "k_$L.bin" "v_$L.bin" "keep_full_$L.bin" mask.bin cfg1.bin "out_dense_$L.bin" 12 2 "$L" 128 2>&1 | grep -E "bench|OK|FAIL|rc="
done
