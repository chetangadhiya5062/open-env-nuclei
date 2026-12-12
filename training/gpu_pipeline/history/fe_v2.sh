#!/usr/bin/env bash
# FE benchmark on the fixed generator (shared world effects), data in training/runs/tabular_v2.
source /d/Chetan_Gadhiya-Nuclei/run_env.sh
S=training/logs/fe_v2_status.log
echo "$(date '+%F %T') START 17_fe_benchmark_v2" >> $S
$PY -m training.fe_benchmark --run-name v2 --set data_dir=training/runs/tabular_v2 > training/logs/17_fe_benchmark_v2.log 2>&1
echo "$(date '+%F %T') END   17 rc=$?" >> $S
$PY -m training.fe_benchmark --run-name v2-tuned --set data_dir=training/runs/tabular_v2 tune.enabled=true > training/logs/18_fe_benchmark_v2_tuned.log 2>&1
echo "$(date '+%F %T') END   18 rc=$?" >> $S
