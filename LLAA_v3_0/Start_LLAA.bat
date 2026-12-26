@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  py -3.14 -m venv .venv
  if errorlevel 1 (
    echo Failed to create Python 3.14 virtual environment.
    pause
    exit /b 1
  )
)
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force; & '.\.venv\Scripts\Activate.ps1'; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; python -m pip install --upgrade pip; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; pip install -e '.[dev,stitching]'; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; python -m llaa"
if errorlevel 1 (
  echo LLAA failed to start. Review the error above.
  pause
)
endlocal
