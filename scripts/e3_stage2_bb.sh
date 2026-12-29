#!/bin/bash
# 阶段2：端点 016/026 —— 8B/14B 各跑两档
# 用法（宿主，脱离会话）：nohup setsid bash /tmp/e3_stage2_bb.sh > /tmp/e3_stage2_bb.log 2>&1 &
set -u
docker exec mindie bash -lc '
set -u
source /usr/local/Ascend/ascend-toolkit/set_env.sh >/dev/null 2>&1
V=/root/p2_ascendc/install/vendors/customize
export ASCEND_CUSTOM_OPP_PATH=$V
export LD_LIBRARY_PATH="$V/op_api/lib:/usr/local/Ascend/ascend-toolkit/latest/lib64:${LD_LIBRARY_PATH:-}"
cd /root/p3_src
COMMON="--mode sparse --L 16384 --depths 0.1,0.25,0.5,0.65,0.8,0.9 --seeds 20261111,20261112 --qpool kseg8 --two-stage 1 --mult 2"
run(){
  tag=$1; model=$2; tau=$3; dens=$4
  out=/root/p3/bb_${tag}_${dens}_x36_16384.json
  echo "=== START $tag $dens $(date +%F_%T) ==="
  python3 -u p3_niah_tf.py $COMMON --model $model --dens $dens --tau-dir $tau --out $out
  echo "=== END $tag $dens rc=$? $(date +%F_%T) ==="
}
run llama /models/DeepSeek-R1-Distill-Llama-8B /root/tau_kseg8_llama_sweep 016
run llama /models/DeepSeek-R1-Distill-Llama-8B /root/tau_kseg8_llama_sweep 026
run qwen  /models/Qwen2.5-14B-Instruct        /root/tau_kseg8_qwen_sweep  016
run qwen  /models/Qwen2.5-14B-Instruct        /root/tau_kseg8_qwen_sweep  026
echo "=== STAGE2_DONE $(date +%F_%T) ==="
'
