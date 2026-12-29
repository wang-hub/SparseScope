#!/bin/bash
echo "=== read.md ==="
cat /home/HwHiAiUser/data/read.md 2>/dev/null
echo "=== MindieImage ==="
find /home/HwHiAiUser/data/MindieImage -maxdepth 3 -type f 2>/dev/null | sed -n '1,40p'
echo "=== VllmAscendImage ==="
find /home/HwHiAiUser/data/VllmAscendImage -maxdepth 2 -type f 2>/dev/null | sed -n '1,30p'
echo "=== startdocker-vllmAscend.sh ==="
cat /home/HwHiAiUser/data/VllmAscendImage/startdocker-vllmAscend.sh 2>/dev/null
echo "=== run_prof.sh ==="
cat /home/HwHiAiUser/data/run_prof.sh 2>/dev/null
echo "=== parse_trace.sh ==="
cat /home/HwHiAiUser/data/parse_trace.sh 2>/dev/null
echo "=== DONE5 ==="
