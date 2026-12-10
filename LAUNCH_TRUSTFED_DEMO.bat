@echo off
setlocal EnableDelayedExpansion
cd /d "%~dp0"
title TrustFed-SDN Desktop Control Center

set "PY=.venv\Scripts\python.exe"
set "PYW=.venv\Scripts\pythonw.exe"
set "HUB_URL=http://127.0.0.1:8050/hub"
set "CHECK_URL=http://127.0.0.1:8050/api/hub/status"

if not exist "%PY%" (
    echo [ERROR] Python venv not found at "%PY%".
    echo Run "make.cmd install" first to initialize the environment.
    pause
    exit /b 1
)

REM Start TrustFed Control Hub silently in the background if not already running
"%PY%" -c "import urllib.request; urllib.request.urlopen('%CHECK_URL%', timeout=1)" >nul 2>&1
if %ERRORLEVEL% NEQ 0 (
    if exist "%PYW%" (
        start "" /b "%PYW%" demo\studio_server.py --lan --hub --no-browser
    ) else (
        start "" /min "%PY%" demo\studio_server.py --lan --hub --no-browser
    )
    for /L %%i in (1,1,20) do (
        "%PY%" -c "import urllib.request; urllib.request.urlopen('%CHECK_URL%', timeout=1)" >nul 2>&1
        if !ERRORLEVEL! EQU 0 goto launch_gui
        timeout /t 1 /nobreak >nul
    )
)

:launch_gui
set "EDGE1=%ProgramFiles(x86)%\Microsoft\Edge\Application\msedge.exe"
set "EDGE2=%ProgramFiles%\Microsoft\Edge\Application\msedge.exe"
set "CHROME1=%ProgramFiles%\Google\Chrome\Application\chrome.exe"
set "CHROME2=%ProgramFiles(x86)%\Google\Chrome\Application\chrome.exe"

if exist "%EDGE1%" (
    start "" "%EDGE1%" "--app=%HUB_URL%" "--window-size=1320,860"
    exit /b 0
)
if exist "%EDGE2%" (
    start "" "%EDGE2%" "--app=%HUB_URL%" "--window-size=1320,860"
    exit /b 0
)
if exist "%CHROME1%" (
    start "" "%CHROME1%" "--app=%HUB_URL%" "--window-size=1320,860"
    exit /b 0
)
if exist "%CHROME2%" (
    start "" "%CHROME2%" "--app=%HUB_URL%" "--window-size=1320,860"
    exit /b 0
)

start "" "%HUB_URL%"
exit /b 0
