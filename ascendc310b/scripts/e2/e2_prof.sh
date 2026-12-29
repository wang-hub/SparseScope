set +u
source /usr/local/Ascend80/ascend-toolkit/set_env.sh >/dev/null 2>&1
V=/root/sfa/install_sfa/packages/vendors/customize
export LD_LIBRARY_PATH="$V/op_api/lib:/usr/local/Ascend80/ascend-toolkit/latest/lib64:${LD_LIBRARY_PATH:-}"
export ASCEND_CUSTOM_OPP_PATH="$V"
ST=/root/sfa/e2
D=$ST/case
OUT=$ST/prof
rm -rf $OUT; mkdir -p $OUT
cd $D
# 单次执行（warmup=0, iters=1），交给 msprof 采集
msprof --application="/root/sfa/sfa_bench q.bin k.bin v.bin keep.bin mask.bin cfg.bin out.bin 8 8 4096 128 0 1" \
  --output=$OUT --ai-core=on --aicpu=off 2>&1 | tail -20
echo "=== prof tree ==="
find $OUT -maxdepth 3 -type f | head -40
