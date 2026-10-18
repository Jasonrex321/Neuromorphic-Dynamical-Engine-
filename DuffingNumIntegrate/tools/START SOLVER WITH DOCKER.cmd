@echo off
cd /d "%~dp0.."
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0docker.ps1" -Mode solver
if errorlevel 1 pause
