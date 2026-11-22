@echo off
cd /d "%~dp0"
set "PYTHONPATH=%~dp0RVC;%PYTHONPATH%"
set "PYTHONSAFEPATH=1"
set "PYTHONIOENCODING=utf-8"
set "PATH=%~dp0RVC;%PATH%"
"%~dp0.venv\Scripts\python.exe" scripts\check_setup.py
pause
