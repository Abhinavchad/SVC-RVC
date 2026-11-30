# Copy one voice (<voice>_gen.onnx + .json) and optional test vocals to the phone's SVC-RVC app.  The app must already be installed.
#   powershell -ExecutionPolicy Bypass -File .\push_voice.ps1 -Voice richa
param([string]$Voice = "richa", [string]$Models = "..\exports\int8", [string]$Vocals = "..\test_inputs_phone")
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$Pkg = "com.svcrvc.app"; $Remote = "/sdcard/Android/data/$Pkg/files"
$adb = (Get-Command adb -ErrorAction SilentlyContinue).Source
if (-not $adb) { foreach ($sdk in @($env:ANDROID_SDK_ROOT, $env:ANDROID_HOME, "$env:LOCALAPPDATA\Android\Sdk", "$HOME\Android\sdk")) { if ($sdk -and (Test-Path "$sdk\platform-tools\adb.exe")) { $adb = "$sdk\platform-tools\adb.exe"; break } } }
if (-not $adb) { throw "adb not found." }
$devices = & $adb devices | Select-String "`tdevice$"
if (-not $devices) { throw "No phone found. Unlock it, enable USB debugging and accept the 'Allow USB debugging' prompt." }
Write-Host "Phone: $(& $adb shell getprop ro.product.manufacturer) $(& $adb shell getprop ro.product.model)" -ForegroundColor Cyan
if (-not (& $adb shell pm list packages $Pkg)) { throw "App $Pkg is not installed - run install_to_phone.ps1 first." }
& $adb shell am start -n "$Pkg/.MainActivity" | Out-Null; Start-Sleep -Seconds 2
foreach ($n in @("${Voice}_gen.onnx", "${Voice}_gen.json")) {
  $f = Join-Path $Models $n; if (-not (Test-Path $f)) { throw "missing $f" }
  & $adb push $f "$Remote/models/$n"; if ($LASTEXITCODE -ne 0) { throw "push failed: $n" }
}
Write-Host "== models now on the phone:" -ForegroundColor Cyan; & $adb shell ls -l "$Remote/models"
if (Test-Path $Vocals) { Get-ChildItem $Vocals -File | ForEach-Object { & $adb push $_.FullName "/sdcard/Download/$($_.Name)" | Out-Null; Write-Host "  vocal -> Download/$($_.Name)" } }
& $adb shell am force-stop $Pkg; & $adb shell am start -n "$Pkg/.MainActivity" | Out-Null
Write-Host "`nDone. In the app pick voice '$Voice', pitch 0 for female singers (+12 for male), then Convert." -ForegroundColor Green
