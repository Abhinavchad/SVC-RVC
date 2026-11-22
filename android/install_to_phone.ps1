# Install the app on a USB-connected Android phone and copy the voice models + test vocals onto it.
#   cd android
#   powershell -ExecutionPolicy Bypass -File .\install_to_phone.ps1                     # debug APK, exports\int8
#   powershell -ExecutionPolicy Bypass -File .\install_to_phone.ps1 -Models ..\exports\fp32
# Needs: adb (Android SDK platform-tools) on PATH or ANDROID_SDK_ROOT / ANDROID_HOME set, USB debugging on.
param(
  [string]$Models = "..\exports\int8",
  [string]$Apk = "app\build\outputs\apk\debug\app-debug.apk",
  [switch]$SkipTestInputs
)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$Pkg = "com.svcrvc.app"
$Remote = "/sdcard/Android/data/$Pkg/files"

$adb = (Get-Command adb -ErrorAction SilentlyContinue).Source
if (-not $adb) {
  foreach ($sdk in @($env:ANDROID_SDK_ROOT, $env:ANDROID_HOME, "$env:LOCALAPPDATA\Android\Sdk", "$HOME\Android\sdk")) {
    if ($sdk -and (Test-Path "$sdk\platform-tools\adb.exe")) { $adb = "$sdk\platform-tools\adb.exe"; break }
  }
}
if (-not $adb) { throw "adb not found. Install Android SDK platform-tools or set ANDROID_SDK_ROOT." }

$devices = & $adb devices | Select-String "`tdevice$"
if (-not $devices) { throw "No phone found. Connect it by USB, enable USB debugging and accept the 'Allow USB debugging' prompt." }
Write-Host "Phone: $(& $adb shell getprop ro.product.manufacturer) $(& $adb shell getprop ro.product.model) / SoC $(& $adb shell getprop ro.soc.model)" -ForegroundColor Cyan

if (-not (Test-Path $Apk)) { throw "APK not found: $Apk  - build it first:  .\gradlew.bat :app:assembleDebug" }
Write-Host "== Installing $Apk" -ForegroundColor Cyan
& $adb install -r $Apk
if ($LASTEXITCODE -ne 0) { throw "adb install failed" }

Write-Host "== Copying models from $Models" -ForegroundColor Cyan
& $adb shell mkdir -p "$Remote/models" "$Remote/inputs"
$files = Get-ChildItem $Models -File | Where-Object { $_.Name -match '\.(onnx|json)$' -and $_.Name -notmatch 'fp16compute' }
if (-not $files) { throw "No .onnx files in $Models - run scripts\export_onnx.py and scripts\quantize_onnx.py first (see docs\ON_DEVICE_PLAN.md)." }
foreach ($f in $files) { & $adb push $f.FullName "$Remote/models/$($f.Name)" | Out-Null; Write-Host "  $($f.Name)" }

if (-not $SkipTestInputs -and (Test-Path ..\test_inputs)) {
  Write-Host "== Copying test vocals to the phone's Download folder" -ForegroundColor Cyan
  Get-ChildItem ..\test_inputs -Filter *.wav | ForEach-Object {
    & $adb push $_.FullName "/sdcard/Download/$($_.Name)" | Out-Null; Write-Host "  /sdcard/Download/$($_.Name)"
  }
}

& $adb shell am start -n "$Pkg/.MainActivity" | Out-Null
Write-Host "`nDone. The app is open on the phone. Pick a file from Download, set the pitch, press Convert." -ForegroundColor Green
Write-Host "Live log:  & '$adb' logcat -s SvcRvc"
