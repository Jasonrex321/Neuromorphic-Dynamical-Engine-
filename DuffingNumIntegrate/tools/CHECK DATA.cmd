@echo off
cd /d "%~dp0.."
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0start.ps1" -CheckOnly
echo.
if errorlevel 1 (echo Check failed. Restore the original accepted data before training.) else (echo Check passed. Original data match the accepted release.)
pause
