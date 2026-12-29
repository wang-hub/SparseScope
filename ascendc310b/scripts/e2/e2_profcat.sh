set +u
P=$(ls -d /root/sfa/e2/prof/PROF_* 2>/dev/null | tail -1)/mindstudio_profiler_output
echo "PROF=$P"
echo "### op_statistic"
cat $P/op_statistic_*.csv 2>/dev/null
echo
echo "### task_time"
cat $P/task_time_*.csv 2>/dev/null
echo
echo "### op_summary (head)"
head -3 $P/op_summary_*.csv 2>/dev/null
echo
echo "### op_summary columns"
head -1 $P/op_summary_*.csv 2>/dev/null | tr ',' '\n' | nl | head -80
