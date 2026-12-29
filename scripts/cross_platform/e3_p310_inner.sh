#!/bin/bash
# E3 310P 侧：对每个 E5-c 用例目录跑 SFA，输出 out_310p.bin 与数值/计时 JSON。
# 在 mindie 容器内执行；用例与脚本放 /tmp（宿主共享）。
set +u
source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null
set -u
V=/root/p2_ascendc/install/vendors/customize
export LD_LIBRARY_PATH="$V/op_api/lib:/usr/local/Ascend/ascend-toolkit/latest/lib64:${LD_LIBRARY_PATH:-}"
export ASCEND_CUSTOM_OPP_PATH="$V"
CASES=${CASES:-/tmp/e3cases}
OUT=${OUT:-/tmp/e3out}
RUNNER=${RUNNER:-/tmp/e3_p310_run.py}
mkdir -p "$OUT"
for d in "$CASES"/*/; do
  [ -f "$d/meta.txt" ] || continue
  name=$(basename "$d")
  echo "=== $name ==="
  python3 "$RUNNER" --case-dir "$d" --out-dir "$OUT/$name" --iters "${ITERS:-5}" --warmup 1 2>&1 | grep -vE 'Warning|warning' | tail -40
done
echo "=== E3 310P DONE ==="
ls -l "$OUT"/*/e3_310p.json 2>/dev/null
