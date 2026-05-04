param(
    [string]$EnvFile = ""
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
$Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"

if (-not (Test-Path $Python)) {
    $Python = "python"
    $env:PYTHONPATH = Join-Path $ProjectRoot "src"
}

$ArgsList = @("-m", "video_gateway.server")

if ($EnvFile) {
    $ArgsList += @("--env-file", $EnvFile)
}

$env:NO_PROXY = "127.0.0.1,localhost"
$env:no_proxy = "127.0.0.1,localhost"
$env:HTTP_PROXY = ""
$env:HTTPS_PROXY = ""
$env:ALL_PROXY = ""

& $Python @ArgsList
