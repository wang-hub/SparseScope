set +u
source /usr/local/Ascend80/ascend-toolkit/set_env.sh >/dev/null 2>&1
P=/root/sfa/proj_ai_core-ascend310b1
echo "=== install ==="
rm -rf /root/sfa/install_sfa
cmake --install $P/build_out80 --prefix /root/sfa/install_sfa > /tmp/b80_install.log 2>&1
echo "[rc=$?]"
tail -5 /tmp/b80_install.log
echo
echo "=== tree ==="
find /root/sfa/install_sfa -maxdepth 5 -type d | head -30
echo
echo "=== aclnn headers ==="
ls /root/sfa/install_sfa/packages/vendors/customize/op_api/include 2>/dev/null
echo
echo "=== header content ==="
cat /root/sfa/install_sfa/packages/vendors/customize/op_api/include/aclnn_sparse_flash_attention.h 2>/dev/null
