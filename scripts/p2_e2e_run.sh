#!/bin/bash
# P2.4 端到端评估（容器内，两阶段）
#
# 阶段 1  select : 用已安装的 BlockScoreSelect 生成 keep（+计时）
# 阶段 2  fa     : 用已安装的 SparseFlashAttn 跑稀疏 FA、稠密参考与精度指标（+计时）
#
# 两个算子安装到同一个 custom OPP 目录会互相覆盖，所以由宿主脚本在阶段间切换安装包。
#
# 环境变量:
#   PHASE    select | fa
#   LAYERS   逗号分隔层号，默认 0,4,9,13,18,22,27
#   DENS     密度标签，默认 010,020,030
#   WORK     Q/K/V 与产物目录，默认 /root/p2_e2e/L16384
#   TAU_DIR  tau 表目录，默认 /root/tau_calib
#   BENCH    aclnn 计时迭代数（0=不计时）
set -u
set -o pipefail

PHASE=${PHASE:-select}
LAYERS=${LAYERS:-0,4,9,13,18,22,27}
DENS=${DENS:-010,020,030}
WORK=${WORK:-/root/p2_e2e/L16384}
SEQ_LEN=${SEQ_LEN:-16384}
TAU_DIR=${TAU_DIR:-/root/tau_calib}
BENCH=${BENCH:-0}
V=/root/p2_ascendc/install/vendors/customize

source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null
export LD_LIBRARY_PATH="$V/op_api/lib:/usr/local/Ascend/ascend-toolkit/latest/lib64:${LD_LIBRARY_PATH:-}"
export ASCEND_CUSTOM_OPP_PATH="$V"

[ -d "$V" ] || { echo "NO_INSTALL $V"; exit 3; }
[ -d "$WORK/layer00" ] || { echo "NO_DUMP $WORK"; exit 3; }

if [ "$BENCH" != "0" ]; then export BENCH; else unset BENCH || true; fi

# 块内因果掩码（fp32 128x128：c<=r 为 0，c>r 为 -3e38）与 cfg=0，只生成一次
if [ ! -f "$WORK/mask.bin" ]; then
  python3 - "$WORK" <<'PY'
import os, sys
import numpy as np
work = sys.argv[1]
r = np.arange(128)
m = np.where(r[:, None] >= r[None, :], 0.0, -3.0e38).astype(np.float32)
m.tofile(os.path.join(work, "mask.bin"))
np.array([0], np.int32).tofile(os.path.join(work, "cfg.bin"))
PY
fi

slice_tau() {
  python3 - "$TAU_DIR" "$1" "$2" "$3" <<'PY'
import os, sys
import numpy as np
tau_dir, layer, tag, out = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
a = np.load(os.path.join(tau_dir, f"tau_d{tag}.npy"))
a[layer].astype(np.float16).tofile(os.path.join(out, f"tau_d{tag}.bin"))
PY
}

if [ "$PHASE" = "select" ]; then
  echo "=== build bs_select_test ==="
  g++ -O2 /root/p2_src/bs_select_main.cpp -o /root/p2_ascendc/bs_select_test \
    -I/usr/local/Ascend/ascend-toolkit/latest/include -I"$V/op_api/include" \
    -L/usr/local/Ascend/ascend-toolkit/latest/lib64 -lascendcl -lnnopbase -lopapi \
    -L"$V/op_api/lib" -lcust_opapi || exit 4
  for L in $(echo "$LAYERS" | tr ',' ' '); do
    LD=$(printf "%s/layer%02d" "$WORK" "$L")
    [ -d "$LD" ] || { echo "SKIP layer $L"; continue; }
    echo "===== select layer $L ====="
    for DG in $(echo "$DENS" | tr ',' ' '); do
      [ -f "$LD/tau_d$DG.bin" ] || slice_tau "$L" "$DG" "$LD"
      cd "$LD" || exit 5
      /root/p2_ascendc/bs_select_test q.bin k.bin "tau_d$DG.bin" 28 4 "$SEQ_LEN" 128 \
        "keep_d$DG.bin" "score_d$DG.bin" > "bs_d$DG.log" 2>&1
      rc=$?
      grep -E "bench|score\[|OK" "bs_d$DG.log" | sed "s/^/  d$DG: /"
      [ $rc -eq 0 ] || { echo "BS_FAIL layer=$L d=$DG rc=$rc"; tail -5 "bs_d$DG.log"; exit 6; }
    done
  done
  echo "===== SELECT_DONE ====="
  exit 0
fi

if [ "$PHASE" = "fa" ]; then
  echo "=== build sfa_test ==="
  g++ -O2 /root/p2_src/sparse_flash_attn_main.cpp -o /root/p2_ascendc/sfa_test \
    -I/usr/local/Ascend/ascend-toolkit/latest/include -I"$V/op_api/include" \
    -L/usr/local/Ascend/ascend-toolkit/latest/lib64 -lascendcl -lnnopbase -lopapi \
    -L"$V/op_api/lib" -lcust_opapi || exit 4
  for L in $(echo "$LAYERS" | tr ',' ' '); do
    LD=$(printf "%s/layer%02d" "$WORK" "$L")
    [ -d "$LD" ] || { echo "SKIP layer $L"; continue; }
    echo "===== fa layer $L ====="
    echo "--- dense PFA reference ---"
    python3 /root/p2_src/p2_e2e_eval.py dense --dir "$LD" --Hq 28 --Hkv 4 --L "$SEQ_LEN" --D 128 || exit 5
    # 自研 kernel 的稠密口径（cfg=1，忽略 keep）：用于算 kernel 自身的密度-时间线性度
    if [ "${KDENSE:-0}" = "1" ] && [ "$L" = "$(echo "$LAYERS" | cut -d, -f1)" ]; then
      echo "--- kernel dense (cfg=1) ---"
      python3 - "$WORK" <<'PY'
import os, sys
import numpy as np
np.array([1], np.int32).tofile(os.path.join(sys.argv[1], "cfg1.bin"))
PY
      cd "$LD" || exit 5
      /root/p2_ascendc/sfa_test q.bin k.bin v.bin "keep_d$(echo "$DENS" | cut -d, -f1).bin" \
        "$WORK/mask.bin" "$WORK/cfg1.bin" "out_kdense.bin" 28 4 "$SEQ_LEN" 128 > "sfa_kdense.log" 2>&1
      grep -E "bench|OK" "sfa_kdense.log" | sed 's/^/  kdense: /'
      rm -f "out_kdense.bin"
    fi
    for DG in $(echo "$DENS" | tr ',' ' '); do
      [ -f "$LD/keep_d$DG.bin" ] || { echo "  SKIP d$DG (no keep)"; continue; }
      cd "$LD" || exit 5
      /root/p2_ascendc/sfa_test q.bin k.bin v.bin "keep_d$DG.bin" "$WORK/mask.bin" "$WORK/cfg.bin" \
        "out_d$DG.bin" 28 4 "$SEQ_LEN" 128 > "sfa_d$DG.log" 2>&1
      rc=$?
      grep -E "bench|OK" "sfa_d$DG.log" | sed "s/^/  d$DG: /"
      [ $rc -eq 0 ] || { echo "SFA_FAIL layer=$L d=$DG rc=$rc"; tail -5 "sfa_d$DG.log"; exit 7; }
      python3 /root/p2_src/p2_e2e_eval.py metrics --dir "$LD" --Hq 28 --Hkv 4 --L "$SEQ_LEN" --D 128 \
        --keep "keep_d$DG.bin" --sparse "out_d$DG.bin" --tag "d$DG" | tail -25
      rm -f "out_d$DG.bin"
    done
    rm -f "$LD/out_dense.npy"
  done
  echo "===== FA_DONE ====="
  exit 0
fi

echo "unknown PHASE=$PHASE"; exit 1
