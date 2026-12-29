#!/bin/bash
echo "=== host /tmp scripts ==="; ls -1 /tmp/*.sh /tmp/*.py 2>/dev/null | sort
echo "=== host /home/HwHiAiUser ==="; ls -l /home/HwHiAiUser 2>/dev/null
echo "=== host result csv ==="; ls -l /home/HwHiAiUser/*.csv /tmp/p0_*.csv 2>/dev/null
echo "=== container /root ==="; docker exec mindie bash -c "ls -l /root 2>/dev/null; echo '--- ascendc_test ---'; find /root/ascendc_test -maxdepth 2 -type d 2>/dev/null | head -20" 2>&1
echo "=== container /tmp py ==="; docker exec mindie bash -c "ls -l /tmp/*.py 2>/dev/null | head -20" 2>&1
echo "=== custom opp installed ==="; docker exec mindie bash -c "ls -d /usr/local/Ascend/cann-8.5.0/opp/vendors/* 2>/dev/null; ls /root/ascendc_test/AddCustom/build_out 2>/dev/null | head" 2>&1
echo "=== DONE_INV ==="
