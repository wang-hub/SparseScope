set +u
N=${1:-5}
shift
for C in "$@"; do
  echo "==== case $C ===="
  for k in $(seq 1 $N); do
    bash /tmp/_b310_run_cases.sh $C 2>&1 | grep -E 'maxrel|nan_out' | tr '\n' ' '
    echo ""
  done
done
