# Installs SVC-RVC.apk and copies shared models, all voices and test vocals to a USB-connected phone (USB debugging ON).
$ErrorActionPreference = "Stop"; Set-Location $PSScriptRoot
$Pkg = "com.svcrvc.app"; $Remote = "/sdcard/Android/data/$Pkg/files"
$adb = (Get-Command adb -ErrorAction SilentlyContinue).Source
if (-not $adb) { foreach ($sdk in @($env:ANDROID_SDK_ROOT, $env:ANDROID_HOME, "$env:LOCALAPPDATA\Android\Sdk", "$HOME\Android\sdk")) { if ($sdk -and (Test-Path "$sdk\platform-tools\adb.exe")) { $adb = "$sdk\platform-tools\adb.exe"; break } } }
if (-not $adb) { throw "adb not found - install Android platform-tools (see README) or use option A." }
& $adb start-server 2>$null | Out-Null
if (-not (& $adb devices | Select-String "`tdevice$")) { throw "No phone found. Unlock it, enable USB debugging and accept the 'Allow USB debugging' prompt." }
Write-Host "Phone: $(& $adb shell getprop ro.product.manufacturer) $(& $adb shell getprop ro.product.model)" -ForegroundColor Cyan
Write-Host "== Installing app" -ForegroundColor Cyan; & $adb install -r SVC-RVC.apk; if ($LASTEXITCODE -ne 0) { throw "adb install failed" }
& $adb shell am start -n "$Pkg/.MainActivity" | Out-Null
for ($i = 0; $i -lt 20; $i++) { Start-Sleep -Milliseconds 500; if ((& $adb shell "ls -d $Remote/models 2>/dev/null" | Measure-Object -Line).Lines -ge 1) { break } }
$files = @(Get-ChildItem shared -File) + @(Get-ChildItem voices -File | Where-Object { $_.Name -match '_gen\.(onnx|json)$' })
$n = 0; foreach ($f in $files) { $n++; Write-Host "  [$n/$($files.Count)] $($f.Name)"; & $adb push $f.FullName "$Remote/models/$($f.Name)" 2>&1 | Out-Null }
if (Test-Path test_vocals) { Get-ChildItem test_vocals -File | ForEach-Object { & $adb push $_.FullName "/sdcard/Download/$($_.Name)" 2>&1 | Out-Null; Write-Host "  vocal -> Download/$($_.Name)" } }
& $adb shell am force-stop $Pkg; & $adb shell am start -n "$Pkg/.MainActivity" | Out-Null
Write-Host "`nDone. Pick a voice, a file from Download, set the pitch (see README), press Convert." -ForegroundColor Green
