#!/bin/bash
set -u
ROOT=/home/HwHiAiUser/sparse_attn_p0
docker cp "$ROOT/scripts/speed/p3_mask_cost.py" mindie:/root/p3_src/ >/dev/null || exit 2
docker exec mindie bash -lc "source /usr/local/Ascend/ascend-toolkit/set_env.sh >/dev/null 2>&1; export LD_LIBRARY_PATH=/usr/local/Ascend/ascend-toolkit/latest/lib64:\$LD_LIBRARY_PATH; cd /root/p3_src && python3 -u p3_mask_cost.py 16384 2>&1 | grep -vE 'Warning|^$'"
