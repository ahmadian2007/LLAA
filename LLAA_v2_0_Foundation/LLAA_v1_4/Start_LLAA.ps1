$ErrorActionPreference = 'Stop'
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force
Set-Location $PSScriptRoot
try {
    $python314 = $null
    if (Get-Command py -ErrorAction SilentlyContinue) {
        & py -3.14 -c "import sys; print(sys.version)" 2>$null
        if ($LASTEXITCODE -eq 0) { $python314 = 'py -3.14' }
    }
    if (-not $python314) {
        throw 'Python 3.14 (64-bit) was not found. Install Python 3.14 and enable the Python launcher.'
    }
    if (-not (Test-Path '.venv\Scripts\python.exe')) {
        & py -3.14 -m venv .venv
        if ($LASTEXITCODE -ne 0) { throw 'Could not create the Python 3.14 virtual environment.' }
    } else {
        $venvVersion = & .\.venv\Scripts\python.exe -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"
        if ($venvVersion.Trim() -ne '3.14') {
            throw "The existing .venv uses Python $venvVersion. Delete .venv and restart to recreate it with Python 3.14."
        }
    }
    . .\.venv\Scripts\Activate.ps1
    python -m pip install --upgrade pip
    if ($LASTEXITCODE -ne 0) { throw 'Could not upgrade pip.' }
    python -m pip install -r requirements.txt
    if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed.' }
    python main.py
    if ($LASTEXITCODE -ne 0) { throw 'LLAA exited with an error.' }
} catch {
    Write-Host "LLAA startup error: $($_.Exception.Message)" -ForegroundColor Red
    Read-Host 'Press Enter to close'
    exit 1
}
