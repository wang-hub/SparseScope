#!/bin/bash
# 容器内统一运行入口：设好 CANN / 自定义算子环境后执行传入的脚本
set -u
source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null
V=/root/p2_ascendc/install/vendors/customize
export ASCEND_CUSTOM_OPP_PATH=$V
export LD_LIBRARY_PATH="$V/op_api/lib:/usr/local/Ascend/ascend-toolkit/latest/lib64:${LD_LIBRARY_PATH:-}"
cd /root/p3_src || exit 1
exec python3 -u "$@"
