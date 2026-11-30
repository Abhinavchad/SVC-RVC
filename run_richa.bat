@echo off
rem Fine-tune on Richa (6.6 min, 40 epochs) and test. About 1 h 15 min.
cd /d "%~dp0"
call "%~dp0run_py.bat" scripts\new_singer_experiment.py --name richa --data datasets\target_voice\richa --heldout datasets\target_voice\richa_heldout --epochs 40 --eval-epochs 20,40 %*
echo.
echo Results: outputs\exp_richa\summary.json
pause
