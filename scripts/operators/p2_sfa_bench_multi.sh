#!/bin/bash
# 多 case 计时：bash p2_sfa_bench_multi.sh "2 3 7"
set -u
for c in ${1:-7}; do
  CASE=$c ITERS=${ITERS:-5} bash "$(dirname "$0")/p2_sfa_bench.sh" 2>&1 | grep -E 'case=|bench'
done
