#!/bin/bash
# 作废 kmean8 口径的 tau 与抽检结果，并停掉正在跑的无效阶段1
set -u
echo "=== kill stage1 (host) ==="
pkill -f e3_stage1_bb.sh 2>/dev/null && echo "killed host wrapper" || echo "no host wrapper"
echo "=== kill stage1 (container) ==="
docker exec mindie bash -c 'pkill -f "e3_stage1_bb" 2>/dev/null; pkill -f "p3_niah_tf.py --mode sparse" 2>/dev/null; sleep 2; ps -ef | grep p3_niah | grep -v grep | wc -l'
sleep 3
echo "=== rename invalid tau dirs ==="
docker exec mindie bash -c 'for t in llama qwen; do d=/root/tau_kseg8_${t}_sweep; [ -d "$d" ] && mv "$d" "${d}_kmean8_bad" && echo "moved $d"; done'
echo "=== rename invalid result json ==="
docker exec mindie bash -c 'f=/root/p3/bb_llama_020_x36_16384.json; [ -f "$f" ] && mv "$f" /root/p3/bb_llama_020_x36_16384_kmean8tau_bad.json && echo moved || echo none'
echo "=== npu ==="
npu-smi info | sed -n '7,10p'
