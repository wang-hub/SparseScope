#!/bin/bash
# 恢复 MindIE 服务（原启动命令，取自容器内 PID 88 的实际 cmdline）
set -u
docker exec -d mindie bash -c '
source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null
source /usr/local/Ascend/mindie/set_env.sh 2>/dev/null
source /usr/local/Ascend/atb-models/set_env.sh 2>/dev/null
source /usr/local/Ascend/nnal/atb/set_env.sh 2>/dev/null
export LD_LIBRARY_PATH=/usr/local/Ascend/cann-8.5.0/aarch64-linux/lib64:$LD_LIBRARY_PATH
export PYTHONPATH=/usr/local/Ascend/cann-8.5.0/python/site-packages:$PYTHONPATH
cd /usr/local/Ascend/mindie/latest/mindie-service && nohup ./bin/mindieservice_daemon > /tmp/mindie.log 2>&1
'
echo "mindie relaunch dispatched"
