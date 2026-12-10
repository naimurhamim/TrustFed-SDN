@echo off
setlocal
REM Cross-machine Windows task runner for TrustFed-SDN.
REM Uses MSYS2/GNU Make when available; otherwise falls back natively to .venv\Scripts\python.exe.

if exist "C:\msys64\mingw64\bin\mingw32-make.exe" (
    "C:\msys64\mingw64\bin\mingw32-make.exe" %*
    exit /b %ERRORLEVEL%
)

where mingw32-make >nul 2>&1
if %ERRORLEVEL% EQU 0 (
    mingw32-make %*
    exit /b %ERRORLEVEL%
)

where make >nul 2>&1
if %ERRORLEVEL% EQU 0 (
    make %*
    exit /b %ERRORLEVEL%
)

set "PY=.venv\Scripts\python.exe"
set "TARGET=%~1"
if "%TARGET%"=="" set "TARGET=help"

if /I "%TARGET%"=="help" (
    echo TrustFed-SDN Windows runner targets ^(native fallback - GNU make not required^):
    echo   install          Install editable package and dev dependencies into .venv
    echo   status           Compare GitHub sync, packages, datasets, and team checklist
    echo   lint             Run ruff and black --check
    echo   format           Format code with black and ruff --fix
    echo   test             Run pytest test suite
    echo   check            Run lint + pytest + package import smoke check
    echo   probe            Run hardware and environment probe script
    echo   demo             Run quick Step 08 live pipeline end-to-end demo
    echo   reproduce        Run full Step 09 evaluation and generate figures/tables
    echo   reproduce-quick  Run fast Step 09 verification and regenerate figures/tables
    echo   qr               Regenerate and verify SVG/PNG/PDF QR codes
    echo   sync-site        Sync results/final/key_numbers.json to website data/key_numbers.json
    echo   check-site       Dry-run verify website KPIs, 49 DOM IDs, figures ^& CNAME
    echo   publish-site     Sync assets, validate website, commit ^& push trust-fed-website
    echo   hub              Launch Control Center Hub + All Modules ^(0.0.0.0^)
    echo   studio           Launch Visual Studio + LAN Arena + Mobile QR ^(0.0.0.0^)
    echo   arena            Launch Live LAN Arena + Mobile QR only ^(lazy ~45 MB RAM^)
    echo   site-preview     Serve ..\07_Website\trustfed-sdn-site locally at http://127.0.0.1:8080
    exit /b 0
)

if not exist "%PY%" (
    echo [ERROR] Virtualenv Python not found at %PY%. Create .venv first.
    exit /b 1
)

if /I "%TARGET%"=="install" (
    "%PY%" -m pip install -e ".[dev]"
    exit /b %ERRORLEVEL%
)
if /I "%TARGET%"=="status" (
    "%PY%" scripts/team_status.py
    exit /b %ERRORLEVEL%
)
if /I "%TARGET%"=="lint" (
    "%PY%" -m ruff check trustfed scripts tests testbed || exit /b 1
    "%PY%" -m black --check trustfed scripts tests testbed || exit /b 1
    exit /b 0
)
if /I "%TARGET%"=="format" (
    "%PY%" -m black trustfed scripts tests testbed || exit /b 1
    "%PY%" -m ruff check --fix trustfed scripts tests testbed || exit /b 1
    exit /b 0
)
if /I "%TARGET%"=="test" (
    "%PY%" -m pytest
    exit /b %ERRORLEVEL%
)
if /I "%TARGET%"=="check" (
    "%PY%" -m ruff check trustfed scripts tests testbed || exit /b 1
    "%PY%" -m black --check trustfed scripts tests testbed || exit /b 1
    "%PY%" -m pytest || exit /b 1
    "%PY%" -c "import trustfed; print('Import check OK: trustfed', trustfed.__version__)" || exit /b 1
    exit /b 0
)
if /I "%TARGET%"=="probe" (
    "%PY%" scripts/probe_hardware.py
    exit /b %ERRORLEVEL%
)
if /I "%TARGET%"=="demo" (
    "%PY%" scripts/run_step08_live.py --demo
    exit /b %ERRORLEVEL%
)
if /I "%TARGET%"=="reproduce" (
    "%PY%" scripts/run_step09_full_evaluation.py
    exit /b %ERRORLEVEL%
)
if /I "%TARGET%"=="reproduce-quick" (
    "%PY%" scripts/run_step09_full_evaluation.py --quick
    exit /b %ERRORLEVEL%
)
if /I "%TARGET%"=="qr" (
    "%PY%" scripts/make_qr.py
    exit /b %ERRORLEVEL%
)
if /I "%TARGET%"=="sync-site" (
    "%PY%" scripts/sync_website_numbers.py
    exit /b %ERRORLEVEL%
)
if /I "%TARGET%"=="check-site" (
    "%PY%" scripts/publish_website.py --dry-run
    exit /b %ERRORLEVEL%
)
if /I "%TARGET%"=="publish-site" (
    "%PY%" scripts/publish_website.py --push
    exit /b %ERRORLEVEL%
)
if /I "%TARGET%"=="hub" (
    "%PY%" demo/studio_server.py --lan --hub
    exit /b %ERRORLEVEL%
)
if /I "%TARGET%"=="studio" (
    "%PY%" demo/studio_server.py --lan
    exit /b %ERRORLEVEL%
)
if /I "%TARGET%"=="arena" (
    "%PY%" demo/studio_server.py --lan --arena-only
    exit /b %ERRORLEVEL%
)
if /I "%TARGET%"=="site-preview" (
    "%PY%" -m http.server 8080 --directory ..\07_Website\trustfed-sdn-site
    exit /b %ERRORLEVEL%
)

echo [INFO] Target "%TARGET%" requires GNU make or is scheduled for a later step ^(see Makefile^).
exit /b 1
