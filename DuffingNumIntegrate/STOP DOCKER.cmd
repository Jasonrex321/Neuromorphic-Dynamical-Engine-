@echo off
cd /d "%~dp0"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\docker.ps1" -Mode stop
echo Stopping keeps your data, exports and reference-cache volume.
pause
