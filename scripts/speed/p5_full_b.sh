#!/bin/bash
# W5 全量（逐模型独立进程）：3 模型 × 3 任务 × 3 条，L=16384，d020
#
# 每个模型单独起一个 python 进程跑「keep + ttft」，跑完即退出释放显存；
# 310P 上被 kill 的进程会短期滞留显存，三模型同进程累积有 OOM 风险。
# 日志：本脚本 stdout -> /tmp/p5_full.log；p5_host.sh 内部再 tee 到 /tmp/p5_host.log
set -u
cd /home/HwHiAiUser/sparse_attn_p0 || exit 1
MODELS_ALL="/models/Qwen2.5-14B-Instruct /models/Qwen2.5-7B-Instruct-hf /models/DeepSeek-R1-Distill-Llama-8B"
FAIL=0

for M in $MODELS_ALL; do
  T=$(basename "$M")
  echo "### [$(date '+%F %T')] $T keep"
  MODELS="$M" bash scripts/speed/p5_host.sh keep || { echo "### KEEP_FAIL $T"; FAIL=1; continue; }
  echo "### [$(date '+%F %T')] $T ttft"
  MODELS="$M" OUT="/root/p5_speed/ttft_$T.json" bash scripts/speed/p5_host.sh ttft || { echo "### TTFT_FAIL $T"; FAIL=1; continue; }
done

bash scripts/speed/p5_host.sh restore || echo "### RESTORE_FAIL"
echo "### [$(date '+%F %T')] ALL DONE fail=$FAIL"
