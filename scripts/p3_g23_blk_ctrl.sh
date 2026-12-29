#!/bin/bash
# 块粒度受控对照：两个短木板任务，各自独立进程（避免同进程连续长上下文触发驱动复位）
# 用法：bash p3_g23_blk_ctrl.sh          -> 后台启动
#       bash p3_g23_blk_ctrl.sh inner    -> 实际执行体
set -u
STATUS=/root/p3/g23blkctrl.status

if [ "${1:-}" != "inner" ]; then
  rm -f "$STATUS"
  nohup bash "$0" inner > /root/p3/g23blkctrl.launch.log 2>&1 &
  echo "LAUNCHED pid=$! status=$STATUS"
  exit 0
fi

source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null
cd /root/p3_src || exit 1

DENS=${DENS:-020}
LOG=/root/p3/g23blkctrl_d${DENS}.log
rm -f "$LOG"

for cfg in "number 0.1" "uuid 0.25"; do
  set -- $cfg
  K=$1; P=$2
  S=20261111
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
