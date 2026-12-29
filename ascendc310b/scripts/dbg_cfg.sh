set +u
source /usr/local/Ascend80/ascend-toolkit/set_env.sh >/dev/null 2>&1
V=/root/sfa/install_sfa/packages/vendors/customize
export LD_LIBRARY_PATH="$V/op_api/lib:/usr/local/Ascend80/ascend-toolkit/latest/lib64:${LD_LIBRARY_PATH:-}"
export ASCEND_CUSTOM_OPP_PATH="$V"
C=${1:-31}
NEWCFG=${2:-93}
D=/root/sfa/work_cases/dbg_case$C
echo "################ case $C with cfg=$NEWCFG ################"
rm -rf $D; mkdir -p $D
python3 /root/sfa/src/p2_sfa_case.py gen --case $C --dir $D > /tmp/gen_dbg_$C.log 2>&1
if [ $? -ne 0 ]; then echo "GEN FAIL $C"; tail -5 /tmp/gen_dbg_$C.log; exit 1; fi
read -r HQ HKV L DD CFG < $D/meta.txt
python3 - "$D" "$NEWCFG" <<'PYEOF'
import sys, numpy as np
d, c = sys.argv[1], int(sys.argv[2])
np.array([c], np.int32).tofile(d + "/cfg.bin")
print("cfg.bin overwritten ->", c)
PYEOF
timeout 180 /root/sfa/sfa_test $D/q.bin $D/k.bin $D/v.bin $D/keep.bin \
  $D/mask.bin $D/cfg.bin $D/out.bin $HQ $HKV $L $DD > /tmp/run_dbg_$C.log 2>&1
echo "run_rc=$?  meta: Hq=$HQ Hkv=$HKV L=$L D=$DD (orig cfg=$CFG, now $NEWCFG)"
tail -3 /tmp/run_dbg_$C.log
python3 - "$D" <<'PYEOF'
import os, sys
import numpy as np
d = sys.argv[1]
Hq, Hkv, L, D = [int(x) for x in open(os.path.join(d, "meta.txt")).read().split()[:4]]
out = np.fromfile(os.path.join(d, "out.bin"), np.float16).reshape(Hq, L, D).astype(np.float32)
bad = ~np.isfinite(out)
print("nan/inf total", int(bad.sum()))
rows = bad.any(axis=2)
print("bad rows per head:", rows.sum(axis=1).tolist())
print("absmax finite:", float(np.nanmax(np.where(bad, 0.0, np.abs(out)))))
for h in range(Hq):
    idx = np.nonzero(rows[h])[0]
    if idx.size:
        print("h=%d badrows=%d first=%s last=%s" % (h, idx.size, idx[:6].tolist(), idx[-3:].tolist()))
PYEOF
