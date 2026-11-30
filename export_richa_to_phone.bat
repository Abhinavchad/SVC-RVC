@echo off
rem Export the denoised Richa model (epoch 40) to ONNX and copy it to the USB-connected phone.
cd /d "%~dp0"
call "%~dp0run_py.bat" scripts\export_onnx.py --model richa_dn_e40_s1160.pth --name richa --skip-shared
if errorlevel 1 goto :err
call "%~dp0run_py.bat" scripts\fp16_gen.py richa
if errorlevel 1 goto :err
powershell -ExecutionPolicy Bypass -File android\push_voice.ps1 -Voice richa
goto :end
:err
echo EXPORT FAILED
:end
echo.
pause
