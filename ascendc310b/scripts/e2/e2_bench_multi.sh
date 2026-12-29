set +u
source /usr/local/Ascend80/ascend-toolkit/set_env.sh >/dev/null 2>&1
V=/root/sfa/install_sfa/packages/vendors/customize
export LD_LIBRARY_PATH="$V/op_api/lib:/usr/local/Ascend80/ascend-toolkit/latest/lib64:${LD_LIBRARY_PATH:-}"
export ASCEND_CUSTOM_OPP_PATH="$V"
ST=/root/sfa/e2
DENS="${DENS:-0.1}"
for L in 2048 4096 8192; do
  D=$ST/case_${L}
  rm -rf $D; mkdir -p $D
  python3 /root/sfa/e1/e1_gen.py --L $L --Hq 8 --Hkv 8 --dens $DENS --cfg 0 --dir $D >/dev/null 2>&1
  cd $D || exit 1
  OUT=$(/root/sfa/sfa_bench q.bin k.bin v.bin keep.bin mask.bin cfg.bin out.bin 8 8 $L 128 1 5 2>&1 | tail -1)
  echo "L=$L dens=$DENS -> $OUT"
done
echo "=== E2_MULTI_DONE ==="
