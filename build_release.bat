@echo off
rem Build ..\SVC-RVC_release (APK + shared models + all voices + test vocals + README). Takes ~30-45 min (exports every voice).
cd /d "%~dp0"
call "%~dp0run_py.bat" scripts\build_release.py > build_release_log.txt 2>&1
type build_release_log.txt
echo.
echo DONE
pause
