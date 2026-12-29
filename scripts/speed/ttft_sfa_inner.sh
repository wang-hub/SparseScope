#!/bin/bash
# C″ 容器内执行体：--stage keep（BRS 安装态）或 --stage ttft（SFA 安装态）
set -u
STAGE=${1:?keep|ttft}
L=${L:-16384}
DENS=${DENS:-020}
ITERS=${ITERS:-3}
WARMUP=${WARMUP:-1}
KEEP=${KEEP:-/root/p3/ttft_sfa}
TAG=${TAG:-}

source /usr/local/Ascend/ascend-toolkit/set_env.sh >/dev/null 2>&1
V=/root/p2_ascendc/install/vendors/customize
export ASCEND_CUSTOM_OPP_PATH=$V
export LD_LIBRARY_PATH="$V/op_api/lib:/usr/local/Ascend/ascend-toolkit/latest/lib64:${LD_LIBRARY_PATH:-}"
cd /root/p3_src || exit 1

echo "START stage=$STAGE L=$L dens=$DENS $(date +%F_%T)"
python3 -u p3_ttft_sfa.py --stage "$STAGE" --L "$L" --dens "$DENS" \
  --keep-dir "$KEEP" --iters "$ITERS" --warmup "$WARMUP" \
  --out "$KEEP/${STAGE}${TAG}.json"
RC=$?
echo "END stage=$STAGE rc=$RC $(date +%F_%T)"
exit $RC
