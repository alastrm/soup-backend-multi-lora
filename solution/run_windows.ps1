param(
    [ValidateSet('cuda', 'cpu')][string]$Device = 'cuda'
)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path $PSScriptRoot -Parent
$pythonPath = Join-Path $projectRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $pythonPath)) {
    throw 'Run .\solution\setup_windows.ps1 first'
}
$env:SOUP_DEVICES = if ($Device -eq 'cuda') { 'cuda:0' } else { 'cpu' }
$env:PYTHONUNBUFFERED = '1'
$env:PYTHONUTF8 = '1'
$env:HF_HUB_DISABLE_TELEMETRY = '1'
$env:TOKENIZERS_PARALLELISM = 'false'
if (-not $env:SOUP_MICRO_TOKENS) { $env:SOUP_MICRO_TOKENS = '512' }
Push-Location $projectRoot
try {
    & $pythonPath -m solution.server
    if ($LASTEXITCODE -ne 0) { throw "Server exited: $LASTEXITCODE" }
} finally {
    Pop-Location
}
