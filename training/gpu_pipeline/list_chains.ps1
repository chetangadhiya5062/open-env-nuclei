# List project chain scripts and training processes (read-only).
Get-CimInstance Win32_Process | Where-Object {
  ($_.Name -eq 'bash.exe' -and $_.CommandLine -match 'bash\.exe"? +/d/\S*pipeline/\S+\.sh *$') -or
  ($_.Name -match '^python' -and $_.CommandLine -match '-m training\.')
} | ForEach-Object { "$($_.ProcessId) $($_.Name) " + ($_.CommandLine -replace '^.*?(/d/\S*pipeline|-m training)', '$1') }
