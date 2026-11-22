@echo off
rem Run any python script inside the .venv:  run_py.bat scripts\prepare_dataset.py --src ... --dst ...
cd /d "%~dp0"
set "PYTHONPATH=%~dp0RVC;%PYTHONPATH%"
set "PYTHONSAFEPATH=1"
set "PYTHONIOENCODING=utf-8"
set "PATH=%~dp0RVC;%PATH%"
"%~dp0.venv\Scripts\python.exe" %*
