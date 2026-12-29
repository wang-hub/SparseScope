#!/bin/bash
# 选择器移植保真度对拍：批量 NPU 实现 vs 逐 head 参考实现（quest/infllm/moba）
set -u
ROOT=/home/HwHiAiUser/sparse_attn_p0
docker cp "$ROOT/scripts/quality/p4_selectors.py" mindie:/root/p3_src/ >/dev/null || exit 2
docker cp "$ROOT/scripts/quality/p4_sel_bench.py" mindie:/root/p3_src/ >/dev/null || exit 2
docker exec mindie bash -lc "source /usr/local/Ascend/ascend-toolkit/set_env.sh >/dev/null 2>&1; export LD_LIBRARY_PATH=/usr/local/Ascend/ascend-toolkit/latest/lib64:\$LD_LIBRARY_PATH; cd /root/p3_src && python3 -u p4_sel_bench.py --L 2048,16384 --nh 40 --hkv 8 --dens 2000 --iters 2 --only quest,infllm,moba"
echo "rc=$?"
