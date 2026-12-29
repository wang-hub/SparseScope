#!/bin/bash
# B 机：容器内准备 RULER 16K / LongBench-v2 ≤16K / PG-19 PPL 数据
set -u
export PATH=/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin
ROOT=/home/HwHiAiUser/sparse_attn_p0
SRC=$ROOT/scripts
docker cp "$SRC/quality/p4_data_prep.py" mindie:/root/p3_src/p4_data_prep.py >/dev/null || exit 1
echo "[ok] script synced $(date '+%F %T')"
docker exec -e HF_ENDPOINT=https://hf-mirror.com -e HF_HOME=/root/.cache/huggingface \
  mindie bash -lc "cd /root/p3_src && nice -n 10 python3 -u p4_data_prep.py \
    --model /models/Qwen2.5-14B-Instruct --out /root/p4_data" 2>&1
echo "[rc=$?] $(date '+%F %T')"
docker exec mindie bash -lc "ls -la /root/p4_data; ls /root/p4_data/ppl | head; wc -l /root/p4_data/*.jsonl"
