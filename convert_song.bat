@echo off
rem Convert one dry-vocal file with a trained model.
rem   convert_song.bat MODEL_NAME input.wav output.wav [semitones]
rem MODEL_NAME = file in RVC\assets\weights (e.g. singerA.pth); index used if RVC\assets\indices\added_*MODEL*.index exists
cd /d "%~dp0RVC"
set "PYTHONPATH=%~dp0RVC;%PYTHONPATH%"
set "PYTHONSAFEPATH=1"
set "PYTHONIOENCODING=utf-8"
set "PATH=%~dp0RVC;%PATH%"
set PITCH=%4
if "%PITCH%"=="" set PITCH=0
"%~dp0.venv\Scripts\python.exe" infer\cli.py --model "assets\weights\%1" --input "%~2" --output "%~3" --pitch %PITCH% --f0-method rmvpe --index-rate 0.5
