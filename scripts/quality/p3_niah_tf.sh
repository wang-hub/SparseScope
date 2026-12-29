#!/bin/bash
# teacher-forcing 口径的 NIAH：dense / sparse 各跑一遍
set -u
ROOT=/home/HwHiAiUser/sparse_attn_p0
docker exec mindie mkdir -p /root/p3_src /root/p3
docker cp "$ROOT/scripts/common/p3_model_run.py" mindie:/root/p3_src/ >/dev/null || exit 2
docker cp "$ROOT/scripts/quality/p3_niah_tf.py" mindie:/root/p3_src/ >/dev/null || exit 2
MODE=${MODE:-dense}
L=${L:-4096}
EXTRA=${EXTRA:-}
docker exec mindie bash -lc "source /usr/local/Ascend/ascend-toolkit/set_env.sh >/dev/null 2>&1; export LD_LIBRARY_PATH=/usr/local/Ascend/ascend-toolkit/latest/lib64:\$LD_LIBRARY_PATH; python3 -u /root/p3_src/p3_niah_tf.py --mode $MODE --L $L $EXTRA --out /root/p3/tf_${MODE}_${L}.json > /root/p3/tf_${MODE}_${L}.log 2>&1; echo rc=\$?; tail -c 6000 /root/p3/tf_${MODE}_${L}.log"
