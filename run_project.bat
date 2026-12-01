@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo Virtual environment not found: .venv
    echo Run: python -m venv .venv
    pause
    exit /b 1
)

:menu
cls
echo Multi-Agent Trader
echo ==================
echo 1. Start dashboard
echo 2. Run one autopilot cycle
echo 3. Start continuous autopilot
echo 4. Test exchange connection
echo 5. Install requirements
echo 6. Exit
echo.
set /p choice="Select an option: "

if "%choice%"=="1" (
    ".venv\Scripts\python.exe" dashboard_app.py
    pause
    goto menu
)
if "%choice%"=="2" (
    ".venv\Scripts\python.exe" autopilot.py --once
    pause
    goto menu
)
if "%choice%"=="3" (
    ".venv\Scripts\python.exe" autopilot.py
    pause
    goto menu
)
if "%choice%"=="4" (
    ".venv\Scripts\python.exe" test_connection.py
    pause
    goto menu
)
if "%choice%"=="5" (
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    pause
    goto menu
)
if "%choice%"=="6" exit /b 0

echo Invalid option.
pause
goto menu
