#!/bin/bash
set -u
source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null
V=/root/p2_ascendc/install/vendors/customize
export LD_LIBRARY_PATH="$V/op_api/lib:/usr/local/Ascend/ascend-toolkit/latest/lib64:$LD_LIBRARY_PATH"
export ASCEND_CUSTOM_OPP_PATH="$V"
chmod +x /root/p2_ascendc/cube_mm_test 2>/dev/null
ARGS=""
[ -n "${CFGS:-}" ] && ARGS="$ARGS --cfgs $CFGS"
[ -n "${VERBOSE:-}" ] && ARGS="$ARGS --verbose"
python3 /root/p2_src/p2_sweep_cube.py --dir /root/p2_ascendc/data_sweep_cube --bin /root/p2_ascendc/cube_mm_test $ARGS
