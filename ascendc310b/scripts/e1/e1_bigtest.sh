set +u
source /usr/local/Ascend80/ascend-toolkit/set_env.sh >/dev/null 2>&1
V=/root/sfa/install_sfa/packages/vendors/customize
export LD_LIBRARY_PATH="$V/op_api/lib:/usr/local/Ascend80/ascend-toolkit/latest/lib64:${LD_LIBRARY_PATH:-}"
export ASCEND_CUSTOM_OPP_PATH="$V"
ST=/root/sfa/e1
BENCHN=${BENCHN:-5}
run_one() {  # L Hq Hkv dens cfg tag
  local L=$1 Hq=$2 Hkv=$3 dens=$4 cfg=$5 tag=$6
  local d=$ST/c_${tag}
  rm -rf $d; mkdir -p $d
  python3 $ST/e1_gen.py --L $L --Hq $Hq --Hkv $Hkv --dens $dens --cfg $cfg --dir $d >/dev/null 2>&1 || { echo "$tag GEN_FAIL"; return; }
  cd $d
  local out
  out=$(BENCH=$BENCHN /root/sfa/sfa_test q.bin k.bin v.bin keep.bin mask.bin cfg.bin out.bin $Hq $Hkv $L 128 2>&1)
  local ms=$(echo "$out" | grep -o 'avg_ms=[0-9.]*')
  echo "tag=$tag L=$L Hq=$Hq Hkv=$Hkv dens=$dens cfg=$cfg :: $ms"
}

# 逼出真实计算时间：大规模、多头、全稠密
run_one 16384 8 8 0.5 2 big_dense_h8
run_one 16384 8 8 0.1 0 big_sparse_h8
run_one 16384 1 1 0.5 2 big_dense_h1
run_one 16384 1 1 0.1 0 big_sparse_h1
