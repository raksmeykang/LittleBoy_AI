@echo off
setlocal enabledelayedexpansion
set "ROOT=%~dp0.."
cd /d "%ROOT%"

set "PYCMD=python"
where py >nul 2>nul
if %errorlevel%==0 set "PYCMD=py -3"

set "PY="
for /f "usebackq delims=" %%P in (`%PYCMD% "%ROOT%\launchers\bootstrap.py"`) do set "PY=%%P"
if not defined PY (
  echo Bootstrap failed. Install Python 3.10+ and try again. 1>&2
  exit /b 1
)

"%PY%" -m littlebit_launcher serve --open %*
