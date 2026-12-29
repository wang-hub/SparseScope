set +u
source /usr/local/Ascend80/ascend-toolkit/set_env.sh >/dev/null 2>&1
export HI_PYTHON=python3
export SFA_TILING_LIB=/root/sfa/proj_ai_core-ascend310b1/build_out80/op_host/libcust_opmaster_rt2.0.so
export PYTHONPATH=/root/sfa/pyshim:${PYTHONPATH:-}
P=/root/sfa/proj_ai_core-ascend310b1
B=$P/build_out80
mkdir -p $B/op_kernel/binary/ascend310b/src $B/op_kernel/binary/ascend310b/bin
# 强制刷新 kernel 源副本（copy 目标无依赖，需手动同步）
cp -f $P/op_kernel/*.* $B/op_kernel/binary/ascend310b/src/
cd $B
echo "=== build kernel binary (target binary) ==="
cmake --build . --target binary -j4 > /tmp/kbin.log 2>&1
echo "[rc=$?]"
grep -nE "error:|Error|fatal|assert|not generated" /tmp/kbin.log | head -30
tail -25 /tmp/kbin.log
echo "=== artifact ts ==="
ls -l $B/op_kernel/binary/ascend310b/bin/sparse_flash_attention/ 2>/dev/null
