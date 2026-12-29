set +u
source /usr/local/Ascend80/ascend-toolkit/set_env.sh >/dev/null 2>&1
export HI_PYTHON=python3
export SFA_TILING_LIB=/root/sfa/proj_ai_core-ascend310b1/build_out80/op_host/libcust_opmaster_rt2.0.so
export PYTHONPATH=/root/sfa/pyshim:${PYTHONPATH}
cd /root/sfa/proj_ai_core-ascend310b1
echo "=== full build ==="
cmake --build build_out80 -j4 > /tmp/b80_all.log 2>&1
echo "[rc=$?]"
grep -n "error:\|Error " /tmp/b80_all.log | head -20
tail -15 /tmp/b80_all.log
