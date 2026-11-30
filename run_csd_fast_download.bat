@echo off
cd /d "%~dp0"
call "%~dp0run_py.bat" scripts\download_csd_fast.py
pause
