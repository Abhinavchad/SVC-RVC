@echo off
rem 1) NUS-48E male download (2nd window)  2) Taylor index sweep with denoised Richa  3) male speech fine-tune (40 ep) + tests
cd /d "%~dp0"
start "NUS download" "%~dp0run_py.bat" scripts\download_nus48e_fast.py
for %%R in (0.5 0.75 1.0) do call "%~dp0run_py.bat" scripts\convert_folder.py --model "richa_dn_e40_s*.pth" --index-rate %%R --index "%~dp0RVC\logs\richa_dn\added_IVF395_Flat_nprobe_1_richa_dn_v2.index" --src test_inputs_taylor_dry --dst outputs\exp_richa_dn\taylor_idx%%R
call "%~dp0run_py.bat" scripts\prep_nus_male.py
if errorlevel 1 goto :err
call "%~dp0run_py.bat" scripts\new_singer_experiment.py --name nus_male --data datasets\target_voice\nus_male --heldout datasets\target_voice\nus_male_heldout --epochs 40 --eval-epochs 20,40 --shift -12
goto :end
:err
echo FAILED - see above
:end
echo.
echo ALL DONE
pause
