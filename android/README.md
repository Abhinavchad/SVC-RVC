# SVC-RVC Android app (on-device singing voice conversion)

Converts a dry vocal into a trained RVC voice **fully offline on the phone**, with ONNX Runtime.
Uses the ONNX models from `scripts/export_onnx.py` + `scripts/quantize_onnx.py` (see `docs/ON_DEVICE_PLAN.md`).

```
android/
├── core/   pure Kotlin pipeline (DSP + 3 ONNX models), no Android code - shared by app and cli
├── cli/    PC test runner for the same pipeline (compare with scripts/onnx_infer.py)
├── app/    the Android app (one screen)
└── install_to_phone.ps1   installs the APK + copies the models to a USB-connected phone
```

How it works (same as RVC's pipeline, `core/.../RvcEngine.kt`):
1. decode audio (any format Android plays) → mono → resample to 16 kHz → peak-normalise
2. 48 Hz high-pass (zero-phase), reflect-pad 1 s each side
3. `fcpe.onnx` → pitch for every 10 ms → fill unvoiced gaps → shift by N semitones
4. long audio is cut near every 38 s at the quietest spot; per piece: `hubert_base.onnx` → content features
5. `<voice>_gen.onnx` (features + pitch + noise) → 40 kHz audio; pieces are trimmed and joined
6. saved as WAV in the app's Music folder; play or share from the app

Not on device: RVC's feature index (`index_rate` = 0). Python measurements show no quality loss from that
on our test set; see `docs/ON_DEVICE_PLAN.md`.

---

## A. Set up the laptop (once)

| Need | How |
|---|---|
| **Android Studio** (Koala 2024.1 or newer) | developer.android.com/studio. On first start let it install the **Android SDK** (Platform 34, Build-Tools 34, Platform-Tools). It also ships the **JDK 17** that Gradle needs. |
| This repo | `git clone https://github.com/Abhinavchad/SVC-RVC.git` |
| **The ONNX models** (not in git, ~175 MB) | either build them with the Python setup in the main README (section 6), **or** copy the folder `exports\int8\` from the other laptop into `SVC-RVC\exports\int8\` |

`exports\int8\` must contain:
```
hubert_base.onnx   (~99 MB, shared by every voice)
fcpe.onnx          (~23 MB, shared)
singerA_gen.onnx   (~53 MB, the voice)
singerA_gen.json   (sample rate etc.)
```
(`singerA_gen_fp16compute.onnx` is an optional experiment - see section E.)

## B. Build the app

**Option 1 - Android Studio (easiest):** *File → Open* → select the `SVC-RVC\android` folder (not the repo root).
Wait for "Gradle sync" to finish, then *Build → Build App Bundle(s) / APK(s) → Build APK(s)*.

**Option 2 - command line** (from `SVC-RVC\android`, PowerShell):
```powershell
$env:JAVA_HOME = "C:\Program Files\Android\Android Studio\jbr"     # JDK 17 that comes with Android Studio
.\gradlew.bat :app:assembleDebug
```
If Gradle says *SDK location not found*: create `android\local.properties` with one line
`sdk.dir=C:/Users/<you>/AppData/Local/Android/Sdk` (Android Studio does this for you on sync).

Result: `android\app\build\outputs\apk\debug\app-debug.apk` (~39 MB; models are not inside the APK).

## C. Put it on the phone

1. Phone: *Settings → About phone →* tap **Build number** 7× → *Settings → Developer options →* **USB debugging** ON.
2. Connect by USB, unlock the phone, accept **"Allow USB debugging?"**.
3. From `SVC-RVC\android`:
   ```powershell
   powershell -ExecutionPolicy Bypass -File .\install_to_phone.ps1
   ```
   This installs the APK, copies `..\exports\int8\*.onnx/.json` to the app's model folder
   (`/sdcard/Android/data/com.svcrvc.app/files/models`) and the test vocals from `..\test_inputs\`
   to the phone's **Download** folder, then opens the app.

**Without a USB cable / adb:** copy `app-debug.apk` and the 4 model files to the phone (Drive, USB storage,
...), install the APK (allow "install unknown apps"), open the app and press **Import model files** - select all 4 files.

## D. Use the app
1. **Models**: the top box lists what is in the model folder; the voice spinner shows every `<voice>_gen.onnx`.
2. **Pick audio file**: a *dry* vocal (no music). wav / mp3 / m4a / flac all work.
3. **Pitch shift**: `+12` for a male singer → singerA (female), `0` for a female singer.
4. **Convert**. The log shows the time per model and the **RTF** (processing time ÷ audio length;
   below 1.0 = faster than real time). The result is saved to
   `/sdcard/Android/data/com.svcrvc.app/files/Music/<input>_<voice>_p<pitch>.wav`.
5. **Play input / Play result / Share**.

Benchmark tips: run the same file twice (the first run includes warm-up); try *CPU threads* (default 8) and
the *XNNPACK* box. Read results live on the PC with `adb logcat -s SvcRvc` (lines starting `RESULT rtf=`).

**Benchmark mode** (no tapping; converts every file in the app's `inputs` folder, which `install_to_phone.ps1` fills
with `test_inputs\*.wav`; files starting with `tenor` get +12):
```powershell
adb shell am start -n com.svcrvc.app/.MainActivity --ez bench true --es threads "4,8" --es xnnpack "false,true" --ei repeat 2
adb logcat -s SvcRvc          # BENCH ... lines, ends with "BENCH DONE"; keep the phone unlocked with the app open
adb pull /sdcard/Android/data/com.svcrvc.app/files/Music/bench_t8_x1 ..\outputs\phone_t8
```
Measured on a OnePlus (Snapdragon 8 Gen 3): **RTF 1.23 with 8 threads** (10 s of audio in ~12 s), generator
~85 % of the time; output quality identical to the PC (details in `docs/ON_DEVICE_PLAN.md`).

Copy results back to the PC:
```powershell
adb pull /sdcard/Android/data/com.svcrvc.app/files/Music ..\outputs\phone
```

## E. Test the Kotlin pipeline on a PC (no phone needed)
`cli` runs exactly the same `core` code on the desktop JVM:
```powershell
cd SVC-RVC\android
.\gradlew.bat :cli:installDist
cli\build\install\cli\bin\cli.bat --models ..\exports\int8 --voice singerA --input ..\test_inputs --output ..\outputs\kotlin_int8 --auto-pitch
```
(run from `SVC-RVC\android`; paths are relative to there.) Compare with the Python pipeline:
```powershell
cd ..
.\run_py.bat scripts\eval_compare.py outputs\ref_fcpe_noidx outputs\kotlin_int8
```
Unit tests (filter vs scipy, padding vs numpy, resampler): `.\gradlew.bat :core:test`.

Verified on the build laptop (RVC checkpoint `singerA_e40`, 4 unseen test clips, mel_l1 vs PyTorch RVC):
noise floor (PyTorch vs itself) 0.503 · Python ONNX int8 0.512 · **Kotlin ONNX int8 0.507** - i.e. identical
within RVC's own randomness.

**Experiment:** `singerA_gen_fp16compute.onnx` does the generator maths in fp16 (fast on ARM phones, very slow
on x86 PCs). To try it on the phone, push it as `singerA16_gen.onnx` (+ copy `singerA_gen.json` to
`singerA16_gen.json`) - it then appears as voice `singerA16` in the spinner.

## F. Using a newer / different voice
After training finishes (or for another voice `myVoice`), on the Python laptop:
```powershell
.\run_py.bat scripts\export_onnx.py --model singerA_e200_s30400.pth --skip-shared   # only the generator changes
.\run_py.bat scripts\quantize_onnx.py
```
then run `install_to_phone.ps1` again (or Import the new `*_gen.onnx` + `.json`). Voices are found by file
name, so several voices can live side by side (`singerA_gen.onnx`, `myVoice_gen.onnx`, ...).

## Troubleshooting
| Problem | Fix |
|---|---|
| Convert button greyed out | model folder is missing `hubert_base.onnx`, `fcpe.onnx` or a `*_gen.onnx` - see the top box |
| `adb push` permission denied (some Android 14+ phones) | use **Import model files** in the app instead |
| App shows "No voice yet" although files were pushed | the model folder was created by adb before the app's first start and the app can't read it: `adb shell rm -rf /sdcard/Android/data/com.svcrvc.app/files/models`, then run `install_to_phone.ps1` again (it opens the app first) |
| App closes on a long song | the whole song is kept in memory; split songs over ~5 min, or use a phone with more RAM |
| `SDK location not found` | create `android\local.properties` (see B) |
| Gradle: *Unsupported class file major version* | Gradle is using the wrong Java; set `JAVA_HOME` to a JDK 17 (Android Studio's `jbr`) |
