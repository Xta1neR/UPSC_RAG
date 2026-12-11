# Registers two Windows scheduled tasks. Run:  powershell -ExecutionPolicy Bypass -File setup_tasks.ps1
$dir = Split-Path -Parent $MyInvocation.MyCommand.Path
New-Item -ItemType Directory -Force -Path "$dir\data\logs" | Out-Null

# 1) 05:00 daily - generate the day's packet (wakes the PC if allowed; runs ASAP if the PC was off at 5)
$daily = New-ScheduledTaskAction -Execute "$dir\run_daily.bat" -WorkingDirectory $dir
$trig  = New-ScheduledTaskTrigger -Daily -At 5:00AM
$set   = New-ScheduledTaskSettingsSet -StartWhenAvailable -WakeToRun -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -ExecutionTimeLimit (New-TimeSpan -Hours 3)
Register-ScheduledTask -TaskName "UPSC Daily Packet" -Action $daily -Trigger $trig -Settings $set -Force | Out-Null

# 2) start the web server whenever you log in
$srv  = New-ScheduledTaskAction -Execute "$dir\run_server.bat" -WorkingDirectory $dir
$t2   = New-ScheduledTaskTrigger -AtLogOn
$set2 = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -ExecutionTimeLimit ([TimeSpan]::Zero) -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 1)
Register-ScheduledTask -TaskName "UPSC Server" -Action $srv -Trigger $t2 -Settings $set2 -Force | Out-Null

Write-Host "Done. Tasks registered: 'UPSC Daily Packet' (05:00) and 'UPSC Server' (at logon)."
Write-Host "Test now with:  schtasks /run /tn `"UPSC Server`""
