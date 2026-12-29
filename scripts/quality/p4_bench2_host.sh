#!/bin/bash
# W4 选择开销微基准 v2 宿主侧入口：同步脚本到容器后执行 p4_sel_bench2.py
#   bash p4_bench2_host.sh 8192,16384
# 结果默认取回 /home/HwHiAiUser/sparse_attn_p0/results/p4_bench2/sel_bench2_<stamp>.json
set -u
ROOT=/home/HwHiAiUser/sparse_attn_p0
L="${L:-8192,16384}"
NH="${NH:-40}"
HKV="${HKV:-8}"
DENS="${DENS:-2000}"
ITERS="${ITERS:-5}"
SELS="${SELS:-quest infllm moba xattn static random oracle}"
OUTDIR="${OUTDIR:-$ROOT/results/p4_bench2}"
STAMP=$(date +%Y%m%d_%H%M%S)
mkdir -p "$OUTDIR"
exec > >(tee -a "$OUTDIR/bench2_$STAMP.log") 2>&1
for f in common/p3_model_run.py quality/p4_selectors.py quality/p4_sel_bench2.py; do
  docker cp "$ROOT/scripts/$f" "mindie:/root/p3_src/$(basename "$f")" >/dev/null || { echo "FAIL cp $f"; exit 1; }
done
echo "[bench2] start $(date '+%F %T') L=$L nh=$NH hkv=$HKV dens=$DENS iters=$ITERS"
docker exec mindie bash -lc "source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null; cd /root/p3_src && \
  python3 -u p4_sel_bench2.py --L $L --nh $NH --hkv $HKV --dens $DENS --iters $ITERS \
  --selectors \"$SELS\" --out /root/p3/sel_bench2.json"
rc=$?
if [ $rc -eq 0 ]; then
  docker cp mindie:/root/p3/sel_bench2.json "$OUTDIR/sel_bench2_$STAMP.json" >/dev/null 2>&1 \
    && echo "[get] sel_bench2_$STAMP.json"
else
  echo "[fail] rc=$rc"
fi
echo "[bench2] done $(date '+%F %T')"
exit $rc
