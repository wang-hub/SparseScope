#!/bin/bash
# 模型级评估入口（容器内执行）
#   ARGS="--mode dense --task ttft --len 16384 --iters 3 --time-attn 1" bash scripts/common/p3_run.sh
# 日志同时写到容器内 /root/p3/run.log，避免 ssh 管道缓冲看不到进度
set -u
ROOT=/home/HwHiAiUser/sparse_attn_p0
ARGS=${ARGS:-}
LOG=${LOG:-/root/p3/run.log}
docker exec mindie mkdir -p /root/p3_src /root/p3
docker cp "$ROOT/scripts/common/p3_model_run.py" mindie:/root/p3_src/ >/dev/null || exit 2
docker exec mindie bash -lc "source /usr/local/Ascend/ascend-toolkit/set_env.sh >/dev/null 2>&1; export LD_LIBRARY_PATH=/usr/local/Ascend/ascend-toolkit/latest/lib64:\$LD_LIBRARY_PATH; python3 -u /root/p3_src/p3_model_run.py $ARGS > $LOG 2>&1; echo rc=\$?; tail -c 4000 $LOG"
