param([switch]$InstallZedApi)
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)
if (!(Test-Path '.venv/Scripts/python.exe')) {
    py -3.12 -m venv .venv
    if ($LASTEXITCODE) { throw 'Could not create Python 3.12 environment' }
}
$python = Join-Path (Get-Location) '.venv/Scripts/python.exe'
& $python -m pip install --upgrade pip
if ($LASTEXITCODE) { throw 'pip upgrade failed' }
& $python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
if ($LASTEXITCODE) { throw 'PyTorch installation failed' }
& $python -m pip install -r requirements.txt
if ($LASTEXITCODE) { throw 'Project dependencies failed' }
if ($InstallZedApi) {
    $zedScript = @('C:/Program Files (x86)/ZED SDK/get_python_api.py', 'C:/Program Files/ZED SDK/get_python_api.py') | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
    if (!$zedScript) { throw 'Install native Windows ZED SDK first' }
    New-Item -ItemType Directory -Force -Path 'tmp/zed' | Out-Null
    & $python $zedScript --path (Join-Path (Get-Location) 'tmp/zed')
    if ($LASTEXITCODE) { throw 'ZED Python API installation failed' }
}
& $python scripts/check_environment.py
