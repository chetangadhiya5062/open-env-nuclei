# Stop a pipeline track and every python process it started.
#   powershell -File stop_track.ps1 -Pattern gpu_track     (or cpu_track)
# Stopping only the outer bash leaves the script running on Windows, and the script then starts its next step.
param([Parameter(Mandatory = $true)][string]$Pattern)
$procs = Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'bash.exe' -and $_.CommandLine -like "*$Pattern*" }
foreach ($p in $procs) { taskkill /PID $p.ProcessId /T /F 2>$null | Out-Null; "killed tree $($p.ProcessId)" }
