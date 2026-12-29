#!/bin/bash
# 14B 密度扫描：d016/d018/d022/d024/d026（d020 已由门控批次落盘）
# 两段式 + PyRerank（与 14B d020 门控同口径；kernel/PyRerank 选择逐位一致已由 8B 16K 门控验证）
set +u
source /usr/local/Ascend/ascend-toolkit/set_env.sh >/dev/null 2>&1
V=/root/p2_ascendc/install/vendors/customize
export ASCEND_CUSTOM_OPP_PATH=$V
export LD_LIBRARY_PATH="$V/op_api/lib:/usr/local/Ascend/ascend-toolkit/latest/lib64:${LD_LIBRARY_PATH:-}"
cd /root/p3_src || exit 1
mkdir -p /root/p3/sweep14b

COMMON="--mode sparse --model /models/Qwen2.5-14B-Instruct --L 16384 \
 --depths 0.1,0.25,0.5,0.65,0.8,0.9 --kinds number,word,uuid \
 --seeds 20261111,20261112 --qpool kseg8 --two-stage 1 --mult 2"

for d in 016 018 022 024 026; do
  out=/root/p3/sweep14b/s2s${d}_x36_16384.json
  if [ -s "$out" ]; then echo "[skip] d$d exists"; continue; fi
  echo "=== SWEEP14B d$d START $(date +%F_%T) ==="
  P3_BRS_PY=1 python3 -u p3_niah_tf.py $COMMON --dens $d --out $out
  echo "=== SWEEP14B d$d rc=$? END $(date +%F_%T) ==="
done

echo "=== SWEEP14B ALL DONE $(date +%F_%T) ==="
python3 analyze_sweep.py --dir /root/p3/sweep14b --dense /root/p3/gate14b_dense_16k.json
echo "=== ANALYZE rc=$? $(date +%F_%T) ==="
