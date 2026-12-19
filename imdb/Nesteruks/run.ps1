param([ValidateSet('app', 'web', 'train', 'quick', 'predict', 'test', 'report', 'check')][string]$Task = 'app')
$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    $env:PYTHONUTF8 = '1'
    $env:MPLCONFIGDIR = Join-Path $PSScriptRoot '.cache/matplotlib'
    $runtimePath = Join-Path $PSScriptRoot '.runtime/python.exe'
    if (Test-Path -LiteralPath '.venv/Scripts/python.exe') { $projectPython = Join-Path $PSScriptRoot '.venv/Scripts/python.exe' }
    elseif (Test-Path -LiteralPath $runtimePath) { $projectPython = $runtimePath }
    else { $projectPython = 'python' }
    & $projectPython run.py $Task
    if ($LASTEXITCODE -ne 0) { throw "Project command failed with exit code $LASTEXITCODE" }
} finally { Pop-Location }
