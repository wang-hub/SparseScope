#!/bin/bash
# 停止 MindIE 服务，释放其预占的设备内存（默认配置约 79 GB，用于 τ 标定）
# 容器重启策略为 no，停止后不会自动拉起；恢复用 mindie_start.sh
set -u
echo "=== before ==="
npu-smi info | grep -E '310P' | head -1
docker exec mindie bash -c 'pkill -TERM -f mindieservice_daemon' 2>/dev/null

for i in $(seq 1 30); do
  n=$(docker exec mindie bash -c 'ps -ef | grep -E "mindieservice_daemon|mindie_llm_backend" | grep -v grep | wc -l' 2>/dev/null)
  echo "[stop] residual procs=$n (${i})"
  [ "${n:-1}" = "0" ] && break
  sleep 2
done

docker exec mindie bash -c 'pkill -KILL -f mindieservice_daemon; pkill -KILL -f mindie_llm_backend' 2>/dev/null
sleep 5
echo "=== after ==="
npu-smi info | grep -E '310P' | head -1
docker exec mindie bash -c 'ps -ef | grep -E "mindieservice_daemon|mindie_llm_backend" | grep -v grep | wc -l'
free -g | head -2
