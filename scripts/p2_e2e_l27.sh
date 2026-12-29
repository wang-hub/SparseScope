#!/bin/bash
# 层 27：用 kernel 稠密口径做参考重算指标；其余层跑 sink 诊断
set -u
V=/root/p2_ascendc/install/vendors/customize
source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null
export LD_LIBRARY_PATH="$V/op_api/lib:/usr/local/Ascend/ascend-toolkit/latest/lib64:${LD_LIBRARY_PATH:-}"
export ASCEND_CUSTOM_OPP_PATH="$V"
W=/root/p2_e2e/L16384

echo "########## layer 27 (kernel dense baseline) ##########"
cd "$W/layer27" || exit 5
/root/p2_ascendc/sfa_test q.bin k.bin v.bin keep_d010.bin "$W/mask.bin" "$W/cfg1.bin" out_kdense.bin 28 4 16384 128
for DG in d010 d020 d030; do
  /root/p2_ascendc/sfa_test q.bin k.bin v.bin "keep_$DG.bin" "$W/mask.bin" "$W/cfg.bin" "out_$DG.bin" 28 4 16384 128
done
python3 /root/p2_src/p2_e2e_metrics_kd.py --dir "$W/layer27"
python3 - <<'PY'
import numpy as np
a = np.load("/root/p2_e2e/L16384/layer27/out_dense.npy")
print("PFA out_dense nan=%d inf=%d" % (np.isnan(a).sum(), np.isinf(a).sum()))
q = np.fromfile("/root/p2_e2e/L16384/layer27/q.bin", np.float16)
k = np.fromfile("/root/p2_e2e/L16384/layer27/k.bin", np.float16)
print("q maxabs=%.1f nan=%d inf=%d" % (np.abs(q.astype(np.float32)).max(), np.isnan(q).sum(), np.isinf(q).sum()))
print("k maxabs=%.1f nan=%d inf=%d" % (np.abs(k.astype(np.float32)).max(), np.isnan(k).sum(), np.isinf(k).sum()))
PY

for L in 0 9 13 18; do
  echo "########## sink diag layer $L ##########"
  python3 /root/p2_src/p2_e2e_sink.py --dir "$W/layer$(printf %02d $L)" --tag d010
done
echo "########## L27_DONE ##########"
