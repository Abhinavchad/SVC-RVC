@echo off
rem Starts the RVC web UI (training + inference) at http://localhost:7865
cd /d "%~dp0RVC"
rem training subprocesses (train\*.py, infer\*.py) import from the RVC root, so put it on PYTHONPATH
set "PYTHONPATH=%~dp0RVC;%PYTHONPATH%"
rem do not put the script folder (e.g. train) first on sys.path - same as the "-I" flag RVC's own runtime uses
set "PYTHONSAFEPATH=1"
set "PYTHONIOENCODING=utf-8"
rem ffmpeg.exe / ffprobe.exe live in the RVC folder
set "PATH=%~dp0RVC;%PATH%"
set "GRADIO_ANALYTICS_ENABLED=False"
"%~dp0.venv\Scripts\python.exe" webui.py --port 7865 --pycmd "%~dp0.venv\Scripts\python.exe"
pause
