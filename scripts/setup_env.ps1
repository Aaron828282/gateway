param(
    [string]$PythonExe = "python"
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
$VenvPath = Join-Path $ProjectRoot ".venv"

if (-not (Test-Path $VenvPath)) {
    & $PythonExe -m venv $VenvPath
}

$VenvPython = Join-Path $VenvPath "Scripts\python.exe"
$EditableSpec = "$($ProjectRoot)"

& $VenvPython -m pip install --upgrade pip setuptools wheel
& $VenvPython -m pip install -e $EditableSpec

Write-Host "Gateway virtual environment ready at: $VenvPath"
Write-Host "Copy .env.example to .env and fill in your server-side secrets before starting the gateway."
