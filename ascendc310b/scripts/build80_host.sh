set +u
source /usr/local/Ascend80/ascend-toolkit/set_env.sh >/dev/null 2>&1
export HI_PYTHON=python3
P=/root/sfa/proj_ai_core-ascend310b1
cd $P
echo "=== build cust_optiling ==="
cmake --build build_out80 --target cust_optiling -j4 > /tmp/b80_host.log 2>&1
echo "[rc=$?]"
tail -12 /tmp/b80_host.log
echo
echo "=== artifacts ==="
ls -l build_out80/op_host/*.so* 2>/dev/null
echo
echo "=== opp vendors config ==="
cat /usr/local/Ascend80/ascend-toolkit/latest/opp/vendors/config.ini 2>/dev/null
echo
echo "=== existing customize vendor ==="
ls -R /usr/local/Ascend80/ascend-toolkit/latest/opp/vendors/customize 2>/dev/null | head -20
