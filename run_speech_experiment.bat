@echo off
rem Experiment 2: fine-tune on 10 min of singerA's SPEECH, test on SINGING (PC).
rem Safe to start while experiment 1 is still training: it downloads + prepares the data, then waits for it.
cd /d "%~dp0"
"%~dp0.venv\Scripts\python.exe" -m pip install --quiet webrtcvad-wheels
"%~dp0.venv\Scripts\python.exe" -m pip install --quiet --no-deps resemblyzer
call "%~dp0run_py.bat" scripts\speech_experiment.py %*
echo.
echo Results: outputs\exp_speech\summary.json and results.csv ; training times: RVC\logs\singerAsp10\timing.json
pause
