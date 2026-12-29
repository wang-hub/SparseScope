#!/bin/bash
# 层 27 专项：厂商 PFA 稠密参考为 NaN，改用自研 kernel 稠密口径（cfg=1）作参考
# 用法: BENCH=5 bash p2_l27_fa.sh
set -u
HOST_ROOT=/home/HwHiAiUser/sparse_attn_p0
WORK=${WORK:-/root/p2_e2e/L16384}
LD="$WORK/layer27"
BENCH=${BENCH:-0}
V=/root/p2_ascendc/install/vendors/customize

docker cp "$HOST_ROOT/scripts/e2e/p2_e2e_metrics_kd.py" mindie:/root/p2_src/ >/dev/null
docker cp "$HOST_ROOT/ascendc/test/sparse_flash_attn_main.cpp" mindie:/root/p2_src/ >/dev/null

docker exec mindie bash -c "source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null; \
  cd /root/p2_ascendc/SparseFlashAttn || exit 1; \
  RUN=\$(ls build_out/custom_opp_*.run | head -1); \
  bash \"\$RUN\" --quiet --install-path=/root/p2_ascendc/install >/tmp/inst.log 2>&1; \
  ls $V/op_api/include/aclnn_sparse_flash_attn.h" || { echo INSTALL_FAIL; exit 3; }

docker exec -e BENCH="$BENCH" -e WORK="$WORK" -e LD="$LD" -e V="$V" mindie bash -lc '
set -u
source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null
export LD_LIBRARY_PATH="$V/op_api/lib:/usr/local/Ascend/ascend-toolkit/latest/lib64:${LD_LIBRARY_PATH:-}"
export ASCEND_CUSTOM_OPP_PATH="$V"
echo "=== build sfa_test ==="
g++ -O2 /root/p2_src/sparse_flash_attn_main.cpp -o /root/p2_ascendc/sfa_test \
  -I/usr/local/Ascend/ascend-toolkit/latest/include -I"$V/op_api/include" \
  -L/usr/local/Ascend/ascend-toolkit/latest/lib64 -lascendcl -lnnopbase -lopapi \
  -L"$V/op_api/lib" -lcust_opapi || exit 4
python3 -c "import numpy as np; np.array([1],np.int32).tofile(\"$WORK/cfg1.bin\")"
cd "$LD" || exit 5
echo "--- kernel dense (cfg=1) ---"
/root/p2_ascendc/sfa_test q.bin k.bin v.bin keep_d010.bin "$WORK/mask.bin" "$WORK/cfg1.bin" \
  out_kdense.bin 28 4 16384 128 > sfa_kdense.log 2>&1
rc=$?; grep -E "bench|OK" sfa_kdense.log | sed "s/^/  kdense: /"
[ $rc -eq 0 ] || { echo KDENSE_FAIL; tail -5 sfa_kdense.log; exit 6; }
for DG in d010 d020 d030; do
  echo "--- sparse $DG ---"
  /root/p2_ascendc/sfa_test q.bin k.bin v.bin "keep_$DG.bin" "$WORK/mask.bin" "$WORK/cfg.bin" \
    "out_$DG.bin" 28 4 16384 128 > "sfa_$DG.log" 2>&1
  rc=$?; grep -E "bench|OK" "sfa_$DG.log" | sed "s/^/  $DG: /"
  [ $rc -eq 0 ] || { echo "SFA_FAIL $DG"; tail -5 "sfa_$DG.log"; exit 7; }
done
echo "--- metrics vs kernel-dense ---"
python3 /root/p2_src/p2_e2e_metrics_kd.py --dir "$LD" --ref out_kdense.bin
echo "===== L27_FA_DONE ====="
'
