#!/usr/bin/env bash
# Pause after run 1 of day 9 and its evaluation. Resume with chain_day9_resume.sh.
cd /d/Chetan_Gadhiya-Nuclei/open-env-nuclei
S=training/logs/chain_day9_status.log
until grep -q "END   q15_91_eval_q15-grpo-lookahead_preserve-onpol-s42" $S; do sleep 2; done
for i in 1 2 3; do powershell -ExecutionPolicy Bypass -File 'D:\Chetan_Gadhiya-Nuclei\pipeline\pause_day9.ps1'; sleep 3; done
echo "$(date '+%F %T') PAUSED by request, GPU free. Resume: pipeline/chain_day9_resume.sh" >> $S
