@echo off
rem Copy richa_gen.onnx (phone format, already built) to the USB-connected phone.
cd /d "%~dp0"
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -ExecutionPolicy Bypass -File android\push_voice.ps1 -Voice richa
echo.
pause
