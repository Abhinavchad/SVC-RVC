@echo off
rem 1) Taylor de-reverbed pieces with current Richa e40  2) retrain Richa on DENOISED audio (40 ep) + tests  3) Taylor + GT inputs with the denoised model.
cd /d "%~dp0"
call "%~dp0run_py.bat" scripts\convert_folder.py --model richa_e40_s1120.pth --src test_inputs_taylor_dry --dst outputs\exp_richa\custom_e40_idx0
call "%~dp0run_py.bat" scripts\new_singer_experiment.py --name richa_dn --data datasets\target_voice\richa_dn --heldout datasets\target_voice\richa_dn_heldout --epochs 40 --eval-epochs 20,40
call "%~dp0run_py.bat" scripts\convert_folder.py --model "richa_dn_e40_s*.pth" --src test_inputs_taylor_dry --dst outputs\exp_richa_dn\custom_e40_idx0
call "%~dp0run_py.bat" scripts\convert_folder.py --model "richa_dn_e40_s*.pth" --src test_inputs_richa --dst outputs\exp_richa_dn\custom_e40_idx0
echo.
echo ALL DONE: outputs\exp_richa_dn
pause
