#!/bin/bash
# 块粒度受控对照 · 第二 seed（20261112）：验证 64 粒度的收益/无伤是否可复现
# 用法：bash p3_g23_blk_ctrl_s2.sh          -> 后台启动
#       bash p3_g23_blk_ctrl_s2.sh inner    -> 实际执行体
set -u
STATUS=/root/p3/g23blkctrl_s2.status

if [ "${1:-}" != "inner" ]; then
  rm -f "$STATUS"
  nohup bash "$0" inner > /root/p3/g23blkctrl_s2.launch.log 2>&1 &
  echo "LAUNCHED pid=$! status=$STATUS"
  exit 0
fi

source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null
cd /root/p3_src || exit 1

DENS=${DENS:-020}
LOG=/root/p3/g23blkctrl_s2_d${DENS}.log
rm -f "$LOG"

for cfg in "number 0.1" "uuid 0.25"; do
  set -- $cfg
  K=$1; P=$2
  S=20261112
  OUT=/root/p3/g23blkctrl_d${DENS}_${K}_d${P/./}_s${S}.json
  echo "=== RUN dens=$DENS kind=$K depth=$P seed=$S $(date +%F_%T) ===" >> "$LOG"
  python3 -u p3_g23_blk_ctrl.py --L 16384 --dens "$DENS" --kinds "$K" \
    --depths "$P" --seeds "$S" --out "$OUT" >> "$LOG" 2>&1
  RC=$?
  echo "=== rc=$RC $(date +%F_%T) ===" >> "$LOG"
  [ $RC -eq 0 ] && echo "DONE $K d$P s$S $(date +%F_%T)" >> "$STATUS" \
                || echo "FAIL $K d$P s$S rc=$RC $(date +%F_%T)" >> "$STATUS"
  sleep 15
done
echo ALL_DONE $(date +%F_%T) >> "$STATUS"
