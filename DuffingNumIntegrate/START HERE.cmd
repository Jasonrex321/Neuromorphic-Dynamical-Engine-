@echo off
setlocal
cd /d "%~dp0"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\docker.ps1" -Mode data
if errorlevel 1 (
  echo The Docker application could not start. Opening the beginner guide.
  echo The optional local version is tools\START LOCAL APP.cmd.
  start "" "%~dp0READ ME FIRST.html"
  pause
)
