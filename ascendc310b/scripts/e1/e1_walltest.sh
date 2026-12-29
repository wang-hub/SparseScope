set +u
source /usr/local/Ascend80/ascend-toolkit/set_env.sh >/dev/null 2>&1
V=/root/sfa/install_sfa/packages/vendors/customize
export LD_LIBRARY_PATH="$V/op_api/lib:/usr/local/Ascend80/ascend-toolkit/latest/lib64:${LD_LIBRARY_PATH:-}"
export ASCEND_CUSTOM_OPP_PATH="$V"
ST=/root/sfa/e1
wall() {  # tag
  local d=$ST/c_$1; cd $d || { echo "$1 MISSING"; return; }
  read -r HQ HKV L DD CFG < meta.txt
  # 单次运行并检查返回信息
  local one=$( /root/sfa/sfa_test q.bin k.bin v.bin keep.bin mask.bin cfg.bin out.bin $HQ $HKV $L $DD 2>&1 )
  echo "[$1] single-run tail: $(echo "$one" | tr '\n' ' ' | tail -c 200)"
  /root/sfa/sfa_test q.bin k.bin v.bin keep.bin mask.bin cfg.bin out.bin $HQ $HKV $L $DD >/dev/null 2>&1
  local N=3
  local T0=$(date +%s%N)
  for i in $(seq $N); do /root/sfa/sfa_test q.bin k.bin v.bin keep.bin mask.bin cfg.bin out.bin $HQ $HKV $L $DD >/dev/null 2>&1; done
  local T1=$(date +%s%N)
  echo "[$1] L=$L Hq=$HQ Hkv=$HKV cfg=$CFG wall_avg=$(python3 -c "print(f'{($T1-$T0)/$N/1e6:.2f}')") ms"
}
wall big_dense_h8
wall big_sparse_h8
wall big_dense_h1
wall big_sparse_h1
