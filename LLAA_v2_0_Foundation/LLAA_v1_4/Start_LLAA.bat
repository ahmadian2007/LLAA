@echo off
setlocal
cd /d "%~dp0"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0Start_LLAA.ps1"
if errorlevel 1 (
  echo.
  echo LLAA could not start. Review the error above.
  pause
)
