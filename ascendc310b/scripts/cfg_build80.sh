set +u
source /usr/local/Ascend80/ascend-toolkit/set_env.sh >/dev/null 2>&1
export HI_PYTHON=python3
P=/root/sfa/proj_ai_core-ascend310b1
cd $P
rm -rf build_out80
echo "=== configure $(date +%T) ==="
cmake -S . -B build_out80 -DCMAKE_BUILD_TYPE=Release -DENABLE_SOURCE_PACKAGE=True \
  -DENABLE_BINARY_PACKAGE=True -DASCEND_COMPUTE_UNIT=ascend310b -DENABLE_TEST=True \
  -Dvendor_name=customize -DASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend80/ascend-toolkit/latest \
  > /tmp/b80_cfg.log 2>&1
echo "[cfg rc=$?]"
tail -8 /tmp/b80_cfg.log
echo "=== targets ==="
cmake --build build_out80 --target help 2>/dev/null | head -25
