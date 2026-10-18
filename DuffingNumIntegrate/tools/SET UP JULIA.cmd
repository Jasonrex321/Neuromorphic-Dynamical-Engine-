@echo off
cd /d "%~dp0.."
echo This restores the frozen Julia package environment for generating new data.
echo It may download packages and use significant disk space. Existing data need no Julia setup.
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0start.ps1" -SetupJulia
echo.
if errorlevel 1 (echo Setup did not complete. Read the beginner guide.) else (echo Julia packages are ready.)
pause
