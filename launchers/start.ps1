# Windows PowerShell launcher — one backend, same UI, same API.
$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

if (Get-Command py -ErrorAction SilentlyContinue) {
    $py = (& py -3 "$Root\launchers\bootstrap.py" | Select-Object -Last 1)
} elseif (Get-Command python -ErrorAction SilentlyContinue) {
    $py = (& python "$Root\launchers\bootstrap.py" | Select-Object -Last 1)
} else {
    throw "Python not found. Install Python 3.10+ from https://www.python.org/downloads/"
}

if (-not $py) { throw "Bootstrap failed to locate a virtual environment interpreter." }

& $py -m littlebit_launcher serve --open @args
