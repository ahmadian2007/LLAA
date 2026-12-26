@echo off
setlocal
cd /d "%~dp0"
py -3.14 -m venv .venv 2>nul
if errorlevel 1 (
  echo Failed to create Python 3.14 virtual environment.
  pause
  exit /b 1
)
powershell -NoProfile -ExecutionPolicy Bypass -Command "& '.\.venv\Scripts\Activate.ps1'; python -m pip install --upgrade pip; pip install -e '.[dev,stitching]'; python -m llaa"
if errorlevel 1 (
  echo LLAA failed to start. Review the error above.
  pause
)
endlocal
