set +u
C=${1:-0}
N=${2:-8}
for k in $(seq 1 $N); do
  echo "---- run $k case $C ----"
  bash /tmp/_b310_run_cases.sh $C 2>&1 | grep -E 'maxrel|nan_out|"pass"'
done
