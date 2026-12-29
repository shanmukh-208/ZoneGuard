$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
# Use an available Python 3.12. Do not alter the system Python installation.
$pythonCandidate = Join-Path $env:LOCALAPPDATA 'Programs\Python\Python312\python.exe'
if (-not (Test-Path -LiteralPath $pythonCandidate)) {
    $pythonCandidate = (& py -3.12 -c 'import sys; print(sys.executable)' 2>$null)
    if ($LASTEXITCODE -ne 0 -or -not $pythonCandidate) {
        throw 'Python 3.12 was not found. Install Python 3.12 alongside your existing Python, then run this again.'
    }
}
if (-not (Test-Path -LiteralPath '.venv\Scripts\python.exe')) {
    & $pythonCandidate -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw 'Could not create the virtual environment.' }
}
$projectPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
& $projectPython -m ensurepip --upgrade
if ($LASTEXITCODE -ne 0) { throw 'Could not initialize pip.' }
& $projectPython -m pip install --timeout 120 --retries 3 torch==2.9.0 torchvision==0.24.0 --index-url https://download.pytorch.org/whl/cpu
if ($LASTEXITCODE -ne 0) { throw 'CPU PyTorch installation failed. Check your internet connection and DNS, then rerun setup.' }
& $projectPython -m pip install --timeout 120 --retries 3 -r requirements.txt
if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed. Check the error above, then rerun setup.' }
& $projectPython -m pip freeze | Set-Content -Encoding utf8 tested-environment.txt
& $projectPython -m unittest discover -s tests -v
if ($LASTEXITCODE -ne 0) { throw 'Verification failed. See the test output above.' }
Write-Host 'Setup completed. Run .\launch.cmd to open ZoneGuard.'
