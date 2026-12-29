set +u
source /usr/local/Ascend80/ascend-toolkit/set_env.sh >/dev/null 2>&1
V=/root/sfa/install_sfa/packages/vendors/customize
export LD_LIBRARY_PATH="$V/op_api/lib:/usr/local/Ascend80/ascend-toolkit/latest/lib64:${LD_LIBRARY_PATH:-}"
export ASCEND_CUSTOM_OPP_PATH="$V"
ST=/root/sfa/e1
CSV=$ST/e1_results.csv
ITERS=${ITERS:-3}
WARM=${WARM:-1}

echo "L,Hq,Hkv,cfg,dens_target,dens_real,avg_ms" > $CSV

run_case() { # L Hq Hkv dens cfg
  local L=$1 Hq=$2 Hkv=$3 dens=$4 cfg=$5
  local d=$ST/w; rm -rf $d; mkdir -p $d
  local g=$(python3 $ST/e1_gen.py --L $L --Hq $Hq --Hkv $Hkv --dens $dens --cfg $cfg --dir $d 2>&1)
  local dr=$(echo "$g" | grep -o 'dens_real=[0-9.]*' | cut -d= -f2)
  cd $d || return
  local ms=$(/root/sfa/sfa_bench q.bin k.bin v.bin keep.bin mask.bin cfg.bin out.bin $Hq $Hkv $L 128 $WARM $ITERS 2>&1 | grep -o 'avg_ms=[0-9.]*' | cut -d= -f2)
  echo "$L,$Hq,$Hkv,$cfg,$dens,$dr,$ms" | tee -a $CSV
}

for SH in "8 8" "8 1"; do
  set -- $SH; HQ=$1; HKV=$2
  for L in 2048 4096 8192 16384; do
    # 稠密因果基线（cfg=1，忽略 keep）
    run_case $L $HQ $HKV 1.0 1
    # 块稀疏（cfg=0，按 keep）：含 dens=1.0 用于量测块稀疏路径自身开销
    for dens in 1.0 0.5 0.3 0.2 0.1; do
      run_case $L $HQ $HKV $dens 0
    done
  done
done
echo "=== DONE -> $CSV ==="
