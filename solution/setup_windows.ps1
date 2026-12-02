param(
    [ValidateSet('cuda', 'cpu')][string]$Device = 'cuda'
)
$ErrorActionPreference = 'Stop'
$env:PYTHONUTF8 = '1'
$projectRoot = Split-Path $PSScriptRoot -Parent
$pythonPath = Join-Path $projectRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $pythonPath)) {
    & py -3.12 -m venv (Join-Path $projectRoot '.venv')
    if ($LASTEXITCODE -ne 0) { throw 'Python 3.12 is required to create .venv' }
}
& $pythonPath -m pip install --disable-pip-version-check 'pip==25.0.1'
if ($LASTEXITCODE -ne 0) { throw 'pip installation failed' }
& $pythonPath -m pip uninstall -y torchao torchvision torchaudio
if ($LASTEXITCODE -ne 0) { throw 'Removing incompatible optional packages failed' }
$wheelIndex = if ($Device -eq 'cuda') { 'https://download.pytorch.org/whl/cu124' } else { 'https://download.pytorch.org/whl/cpu' }
# An explicit local tag lets a repeat setup switch between CPU and CUDA wheels.
$torchWheel = if ($Device -eq 'cuda') { 'torch==2.6.0+cu124' } else { 'torch==2.6.0+cpu' }
& $pythonPath -m pip install --no-deps $torchWheel --index-url $wheelIndex
if ($LASTEXITCODE -ne 0) { throw 'PyTorch installation failed' }
& $pythonPath -m pip install -r (Join-Path $PSScriptRoot 'requirements.lock')
if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed' }
& $pythonPath -m pip check
if ($LASTEXITCODE -ne 0) { throw 'Dependency validation failed' }
Write-Host "Ready. Run: .\solution\run_windows.ps1 -Device $Device"
