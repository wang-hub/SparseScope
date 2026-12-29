set +u
source /usr/local/Ascend80/ascend-toolkit/set_env.sh >/dev/null 2>&1
V=/root/sfa/install_sfa/packages/vendors/customize
export LD_LIBRARY_PATH="$V/op_api/lib:/usr/local/Ascend80/ascend-toolkit/latest/lib64:${LD_LIBRARY_PATH:-}"
export ASCEND_CUSTOM_OPP_PATH="$V"
ST=/root/sfa/e2
D=$ST/case
rm -rf $D; mkdir -p $D
# 固定代表用例：中长序列 + 中等稀疏（E1 中 L4096/dens0.3 ≈ 29.7ms）
python3 /root/sfa/e1/e1_gen.py --L 4096 --Hq 8 --Hkv 8 --dens 0.3 --cfg 0 --dir $D
cat $D/meta.txt
echo "=== bench iters=${ITERS:-5} ==="
cd $D
/root/sfa/sfa_bench q.bin k.bin v.bin keep.bin mask.bin cfg.bin out.bin 8 8 4096 128 ${WARM:-1} ${ITERS:-5}
