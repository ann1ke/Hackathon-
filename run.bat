@echo off
setlocal
cd /d "%~dp0" || exit /b 1
if exist ".venv\Scripts\python.exe" goto existing
where py >nul 2>nul
if not errorlevel 1 goto launcher
where python >nul 2>nul
if errorlevel 1 goto missing
python launch_app.py %*
exit /b %errorlevel%
:launcher
py -3 launch_app.py %*
exit /b %errorlevel%
:existing
".venv\Scripts\python.exe" launch_app.py %*
exit /b %errorlevel%
:missing
echo Install Python 3.11 or newer, then run this launcher again.
exit /b 1
