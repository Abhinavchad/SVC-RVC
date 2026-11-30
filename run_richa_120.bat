@echo off
rem Continue Richa training from epoch 40 to 120 (about 75 min), then test e40/e80/e120.
cd /d "%~dp0"
call "%~dp0run_py.bat" scripts\train_voice.py --data datasets\target_voice\richa --name richa --epochs 120 --skip-to train
call "%~dp0run_py.bat" scripts\new_singer_experiment.py --name richa --data datasets\target_voice\richa --heldout datasets\target_voice\richa_heldout --eval-epochs 40,80,120 --skip-train
echo.
echo Results: outputs\exp_richa\summary.json
pause
