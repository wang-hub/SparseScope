set +u
source /usr/local/Ascend80/ascend-toolkit/set_env.sh >/dev/null 2>&1
V=/root/sfa/install_sfa/packages/vendors/customize
WORK=/root/sfa/sfa_work
SRC=/root/sfa/src
export LD_LIBRARY_PATH="$V/op_api/lib:/usr/local/Ascend80/ascend-toolkit/latest/lib64:${LD_LIBRARY_PATH:-}"
export ASCEND_CUSTOM_OPP_PATH="$V"
C=$1
[ -z "$C" ] && C=91
python3 -c "import struct,sys;open(sys.argv[1],'wb').write(struct.pack('<i',int(sys.argv[2])))" "$WORK/cfg.bin" "$C"
read -r HQ HKV L DD CFG < "$WORK/meta.txt"
echo "=== cfg=$C start $(date +%T) ==="
timeout 60 /root/sfa/sfa_test "$WORK/q.bin" "$WORK/k.bin" "$WORK/v.bin" "$WORK/keep.bin" \
  "$WORK/mask.bin" "$WORK/cfg.bin" "$WORK/out.bin" "$HQ" "$HKV" "$L" "$DD" > /tmp/run_$C.log 2>&1
echo "run_rc=$? $(date +%T)"
tail -3 /tmp/run_$C.log
python3 - "$WORK" <<'PYEOF'
import os, sys
import numpy as np
d = sys.argv[1]
Q = np.fromfile(os.path.join(d,'q.bin'), np.float16).reshape(-1,2048,128).astype(np.float32)
K = np.fromfile(os.path.join(d,'k.bin'), np.float16).reshape(-1,2048,128).astype(np.float32)
raw = np.fromfile(os.path.join(d,'out.bin'), np.float32)
ref = Q[0,:128] @ K[0,:128].T
for name, off, shape in (("off0_NZ", 0, (8,128,16)), ("off16384_ND", 16384, (128,128))):
    blk = raw[off:off+16384]
    x = blk.reshape(shape)
    print(f"{name}: absmax={np.abs(x).max():.4g} nan={np.isnan(x).sum()} zero={int((x==0).sum())}")
    if name.endswith("ND"):
        print(f"  ND vs ref: maxdiff={np.abs(x-ref).max():.4g}  x[0,:6]={x[0,:6]}  ref[0,:6]={ref[0,:6]}")
    else:
        nd = x.transpose(1,0,2).reshape(128,128)
        print(f"  NZ->ND vs ref: maxdiff={np.abs(nd-ref).max():.4g}  nd[0,:6]={nd[0,:6]}")
PYEOF
