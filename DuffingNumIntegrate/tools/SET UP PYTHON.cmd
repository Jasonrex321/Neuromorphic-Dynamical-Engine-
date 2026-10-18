@echo off
cd /d "%~dp0.."
echo This installs the pinned NumPy and h5py packages into the selected Python.
echo Internet access may be needed. You do not need administrator mode.
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0start.ps1" -SetupPython
echo.
if errorlevel 1 (echo Setup did not complete. Read the beginner guide.) else (echo Python packages are ready. Open START HERE.cmd.)
pause
