# Stop the day-9 chain and the run it has just started (nothing else).
Get-CimInstance Win32_Process | Where-Object {
  ($_.Name -eq 'bash.exe' -and $_.CommandLine -match 'pipeline/chain_day9\.sh') -or
  ($_.Name -match '^python' -and $_.CommandLine -match 'training\.train_grpo --run-name q15-grpo-preserve-onpol-s42')
} | Sort-Object Name | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
