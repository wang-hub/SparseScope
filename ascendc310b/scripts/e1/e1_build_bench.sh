set +u
source /usr/local/Ascend80/ascend-toolkit/set_env.sh >/dev/null 2>&1
V=/root/sfa/install_sfa/packages/vendors/customize
export LD_LIBRARY_PATH="$V/op_api/lib:/usr/local/Ascend80/ascend-toolkit/latest/lib64:${LD_LIBRARY_PATH:-}"
export ASCEND_CUSTOM_OPP_PATH="$V"
ST=/root/sfa/e1

echo "=== compile sfa_bench ==="
g++ -O2 $ST/bench_sfa.cpp -o /root/sfa/sfa_bench \
  -I/usr/local/Ascend80/ascend-toolkit/latest/include \
  -I"$V/op_api/include" \
  -L/usr/local/Ascend80/ascend-toolkit/latest/lib64 -lascendcl -lnnopbase -lopapi \
  -L"$V/op_api/lib" -lcust_opapi 2>&1 | tail -20
[ -x /root/sfa/sfa_bench ] || { echo BENCH_BUILD_FAIL; exit 4; }
echo "built /root/sfa/sfa_bench"

b() { # tag
  local d=$ST/c_$1; cd $d || { echo "$1 MISSING"; return; }
  read -r HQ HKV L DD CFG < meta.txt
  /root/sfa/sfa_bench q.bin k.bin v.bin keep.bin mask.bin cfg.bin out.bin $HQ $HKV $L $DD 1 3
}
b big_dense_h8
b big_sparse_h8
b big_dense_h1
b big_sparse_h1
