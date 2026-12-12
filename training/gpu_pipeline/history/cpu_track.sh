#!/usr/bin/env bash
# CPU track: PPO search -> final PPO -> PPO test eval -> FE benchmark (plain, then Optuna-tuned).
# Each step logs to training/logs/<step>.log; a step that fails is recorded and the track continues.
source /d/Chetan_Gadhiya-Nuclei/run_env.sh
STATUS=training/logs/cpu_track_status.log
step() { local name=$1; shift; echo "$(date '+%F %T') START $name: $*" >> $STATUS
  "$@" > training/logs/$name.log 2>&1; local rc=$?
  echo "$(date '+%F %T') END   $name rc=$rc" >> $STATUS; return $rc; }
best_args() { $PY -c "import json,sys;print(' '.join(json.load(open(sys.argv[1]))['set_args']))" "$1"; }

step 10_tune_ppo $PY -m training.tune_ppo --run-name search1 --set base_overrides.n_envs=16 base_overrides.device=cpu n_trials=37
PPO_ARGS=""
[ -f training/runs/ppo_optuna/search1/best.json ] && PPO_ARGS=$(best_args training/runs/ppo_optuna/search1/best.json)
echo "PPO best args: $PPO_ARGS" >> $STATUS
step 11_train_ppo_final $PY -m training.train_ppo --run-name final --set device=cpu n_envs=16 total_timesteps=2000000 $PPO_ARGS
step 12_train_ppo_default $PY -m training.train_ppo --run-name default --set device=cpu n_envs=16 total_timesteps=2000000
step 13_eval_ppo_final $PY -m training.evaluate_ppo --model training/runs/ppo/final/ppo_policy.npz
step 14_eval_ppo_default $PY -m training.evaluate_ppo --model training/runs/ppo/default/ppo_policy.npz
step 15_fe_benchmark $PY -m training.fe_benchmark --run-name v1
step 16_fe_benchmark_tuned $PY -m training.fe_benchmark --run-name v1-tuned --set tune.enabled=true
echo "$(date '+%F %T') CPU TRACK DONE" >> $STATUS
