@echo off
rem Rep Counter: double-click to set up (first time only) and start.
cd /d "%~dp0"
title Rep Counter
set PY=.venv\Scripts\python.exe

if exist "%PY%" goto run

echo.
echo  First-time setup. This takes a few minutes and only happens once.
echo.
set BASE=
py -3.12 --version >nul 2>&1 && set BASE=py -3.12
if not defined BASE python --version 2>nul | findstr /b "Python 3.12" >nul && set BASE=python
if not defined BASE (
    echo  This app needs Python 3.12, and it is not installed.
    echo  1. The download page will open now. Install Python 3.12.
    echo  2. During install, tick "Add python.exe to PATH".
    echo  3. Double-click Start.bat again.
    start "" https://www.python.org/downloads/release/python-31210/
    pause
    exit /b 1
)
echo  [1/3] Creating a private Python folder...
%BASE% -m venv .venv || goto setup_failed
echo  [2/3] Downloading libraries (the slow part)...
"%PY%" -m pip install --disable-pip-version-check -q -r requirements.txt || goto setup_failed
echo  [3/3] Downloading the vision model...
"%PY%" setup_models.py pose_landmarker_lite.task || goto setup_failed

:run
echo.
echo  Starting Rep Counter... the window can take a few seconds to appear.
echo  Press Q or Esc in the window to close it.
if not exist logs mkdir logs
rem The vision library prints pages of harmless notices; they go to a log, not the screen.
"%PY%" p05_rep_counter\rep_counter.py 2> logs\last-run.log
if errorlevel 1 (
    echo.
    echo  Something went wrong. The details are in logs\last-run.log
    echo  Last lines:
    powershell -NoProfile -Command "Get-Content logs\last-run.log -Tail 5"
)
echo.
pause
exit /b 0

:setup_failed
echo.
echo  Setup stopped with an error (see the lines above).
echo  Check your internet connection, then double-click Start.bat again.
if exist .venv rmdir /s /q .venv
pause
exit /b 1
