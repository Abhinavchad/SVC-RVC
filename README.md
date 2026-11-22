# SVC-RVC: RVC v2 singing voice conversion

Train a singing voice with **RVC v2** on a Windows + NVIDIA laptop, convert dry vocals into that voice,
and later run the model on Android.
Target: English singing, dry (no-music) vocals.

> **What a trained model does:** one model = one target voice. Give it any dry vocal (any singer) and it
> keeps the words, melody and timing but replaces the timbre with the target voice.
> To use a full song, first split off the vocals (web UI → *Vocals/Accompaniment Separation*), convert
> them, then mix them back with the instrumental.

---

## Folder map
| Path | What | In git? |
|---|---|---|
| `RVC/` | RVC project (official `main` branch, MIT licence) | code yes, models **no** |
| `scripts/` | our helper scripts (model download, dataset prep, setup check) | yes |
| `*.bat`, `setup_windows.ps1` | launchers and one-time setup | yes |
| `docs/ON_DEVICE_PLAN.md` | on-device plan, results and numbers | yes |
| `docs/PER_USER_VOICE_PLAN.md` | **main product plan**: a personal voice model for every user | yes |
| `android/` | **Android app** (Kotlin + ONNX Runtime) + PC test runner - see [android/README.md](android/README.md) | yes |
| `.venv/` | Python virtual environment (created by setup) | **no** |
| `datasets/raw/` | downloaded open datasets (GTSinger - **non-commercial licence**) | **no** |
| `datasets/target_voice/<name>/` | cleaned training audio, one folder per voice | **no** |
| `test_inputs/` | dry vocals for testing (use singers **not** in training) | **no** |
| `outputs/` | converted audio | **no** |
| `exports/` | ONNX / Android model files | **no** |
| `RVC/assets/weights/`, `RVC/assets/indices/` | **your trained models** (`singerA_eXX.pth`, `.index`) | **no** - copy by hand, see below |
| `RVC/logs/<name>/` | training working folder (checkpoints to resume training) | **no** |

---

## 1. Set up a new laptop

### 1.1 Install these first
| Tool | Notes |
|---|---|
| **NVIDIA driver** | Recent Game Ready / Studio driver. Check with `nvidia-smi` in PowerShell. |
| **Python 3.12 (64-bit)** | From python.org. Tick **"Add python.exe to PATH"**. 3.12 exactly: RVC's pins are for 3.12. |
| **Git** | git-scm.com |
| ~15 GB free disk | venv ~6 GB, base models ~1 GB, dataset 2 GB+, training output |

Check in a new PowerShell window:
```powershell
python --version      # must say 3.12.x
nvidia-smi            # must list your GPU
```

### 1.2 Clone and install (about 15-30 min, ~8 GB download)
```powershell
cd $HOME\Desktop
git clone https://github.com/<your-user>/SVC-RVC.git
cd SVC-RVC
powershell -ExecutionPolicy Bypass -File .\setup_windows.ps1
```
For an **RTX 50-series** GPU use the CUDA 12.8 build instead:
```powershell
powershell -ExecutionPolicy Bypass -File .\setup_windows.ps1 -Cuda cu128
```
The script:
1. checks the GPU,
2. creates `.venv` (Python virtual environment),
3. installs PyTorch 2.7.1 (CUDA 11.8 or 12.8),
4. installs RVC's dependencies from the official PyPI,
5. downloads the base models (HuBERT, RMVPE, v2 pretrained 40k/48k, ffmpeg) from Hugging Face.

### 1.3 Check
```powershell
.\run_check.bat
```
It must end with **`ALL GOOD`** and show your GPU with its VRAM.

### 1.4 (Optional) bring your trained models across
Trained models are not in git. Copy these from the old laptop (USB / cloud drive / GitHub Release asset):

| From old laptop | To new laptop | Needed for |
|---|---|---|
| `RVC\assets\weights\singerA*.pth` (~55 MB each) | same path | converting with the voice |
| `RVC\logs\singerA\added_*.index` | same path | better timbre match (index) |
| `RVC\logs\singerA\` (whole folder) | same path | only to **continue** training |
| `datasets\target_voice\singerA\` | same path | only to **re-train** |

---

## 2. Everyday use
All `.bat` files call `.venv\Scripts\python.exe` directly - **no need to activate the venv**.
They also set the environment RVC needs when it is not run from its own portable runtime:

| Variable | Why |
|---|---|
| `PYTHONPATH=<repo>\RVC` | RVC's sub-scripts (`train\*.py`) import `infer`, `train`, `tools` from the RVC root |
| `PYTHONSAFEPATH=1` | stops Python putting `train\` first on the path (otherwise `import train` finds `train\train.py`) |
| `PATH=<repo>\RVC;...` | `ffmpeg.exe` / `ffprobe.exe` live in `RVC\` |
| `PYTHONIOENCODING=utf-8` | RVC prints Chinese log text; the Windows console would crash on it |

| Do this | Command |
|---|---|
| Start web UI (train + convert) | `.\run_webui.bat` → http://localhost:7865 |
| Run any script in the venv | `.\run_py.bat scripts\<script>.py ...` |
| Convert a vocal | `.\convert_song.bat <model.pth> <in.wav> <out.wav> [semitones]` |
| Use the venv by hand | `.\.venv\Scripts\Activate.ps1` (then set the variables above yourself) |

Always start the web UI with `run_webui.bat`, not `python webui.py` - otherwise training fails with
`No module named 'infer'`, a circular import in `train`, or `ffmpeg` not found.

---

## 3. Get a target voice (needs consent or a suitable licence)
**Option A - open data (GTSinger, non-commercial).** English singers: `EN-Alto-1`, `EN-Alto-2`, `EN-Tenor-1`.
```powershell
.\run_py.bat scripts\download_gtsinger.py --list
.\run_py.bat scripts\download_gtsinger.py --include "English/EN-Alto-1/*_Group/*.wav"
```
Speech clips (`Paired_Speech_Group`) are skipped by default - we only want singing.

**Option B - a person who agreed to be cloned:** put their dry vocal recordings in a folder.

Clean them (aim for 20-30 min of dry singing). `--shuffle` samples evenly across sub-folders
(techniques / songs) instead of taking the first 30 min alphabetically:
```powershell
.\run_py.bat scripts\prepare_dataset.py --src datasets\raw\GTSinger\English\EN-Alto-1 --dst datasets\target_voice\singerA --max-minutes 30 --shuffle
```

---

## 4. Train in the web UI
`.\run_webui.bat` → http://localhost:7865 → **Train** tab. Values used for `singerA` on an RTX 3050 Laptop (4 GB):

| Setting | Value |
|---|---|
| Experiment name | `singerA` |
| Target sample rate | 40k |
| Pitch guidance (f0) | true |
| Version | v2 |
| Training folder | full path to `datasets\target_voice\singerA` |
| Pitch extractor | rmvpe (GPU) |
| Save frequency | 10 |
| Total epochs | 200 |
| Batch size | 4 (uses ~3.6 GB of 4 GB; lower to 2 on out-of-memory, raise on bigger GPUs) |
| Save only latest ckpt | Yes |
| Cache dataset to GPU | No |
| Save small model to weights each time | Yes |
| Pretrained G / D | `assets/pretrained_v2/f0G40k.pth` / `f0D40k.pth` |

Click **One-click training**. On the RTX 3050 Laptop: ~2-3 min per epoch → 200 epochs ≈ 7-9 h.
Progress: `RVC\logs\singerA\train.log` (`====> Epoch: N`). A model is saved every 10 epochs to
`RVC\assets\weights\singerA_e<epoch>_s<step>.pth`; the feature index is built automatically at the end.

Notes:
- A few `ValueError: array of sample points is empty` tracebacks during F0 extraction are harmless
  (slices with no pitch, e.g. breaths, are skipped).
- Small datasets overfit: compare checkpoints by ear instead of just taking the last one.
- Re-running One-click training with the same experiment name **resumes** from `RVC\logs\<name>\G_*.pth / D_*.pth`.

### Build the index while training is still running (optional)
The web UI's index button waits until training ends. To build it now (CPU only, safe during training):
```powershell
cd RVC
$env:PYTHONPATH="$PWD"; $env:PYTHONSAFEPATH="1"; $env:PYTHONIOENCODING="utf-8"
..\.venv\Scripts\python.exe train\train_index.py singerA v2 "$PWD\assets\indices" 4 single
cd ..
```

---

## 5. Convert a test vocal
```powershell
.\convert_song.bat singerA_e200_s30400.pth test_inputs\song1.wav outputs\song1_singerA.wav 0
```
- Model name = a file in `RVC\assets\weights\` (check the exact name there).
- Last number = pitch shift in semitones: `+12` male → female voice, `-12` female → male, `0` same range.
- While training is using the GPU, convert on the CPU instead (avoids out-of-memory):
  ```powershell
  $env:CUDA_VISIBLE_DEVICES=""; .\convert_song.bat singerA_e30_s4560.pth test_inputs\tenor1.wav outputs\tenor1_e30.wav 12
  ```

---

## 6. On-device (ONNX + Android app)
Exports HuBERT + FCPE (instead of RMVPE) + the voice generator to ONNX, verifies them against PyTorch,
quantises (511 MB → 175 MB, no measurable quality loss) and runs conversion with ONNX Runtime only.
```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-ondevice.txt
.\run_py.bat scripts\export_onnx.py --model singerA_e40_s6080.pth
.\run_py.bat scripts\quantize_onnx.py
.\run_py.bat scripts\onnx_infer.py --models exports\int8 --input test_inputs\tenor1.wav --output outputs\tenor1_onnx.wav --pitch 12
```
Don't run exports while training: on a 16 GB laptop the two together can run out of memory.
Results, numbers and next steps: [docs/ON_DEVICE_PLAN.md](docs/ON_DEVICE_PLAN.md). Model files go to `exports/` (git-ignored).

**Android app:** build, install and use it with [android/README.md](android/README.md). Short version, on a laptop
with Android Studio and the `exports\int8\` folder in place:
```powershell
cd android
.\gradlew.bat :app:assembleDebug
powershell -ExecutionPolicy Bypass -File .\install_to_phone.ps1
```

---

## Troubleshooting
| Symptom | Fix |
|---|---|
| `run_check.bat` says GPU NOT AVAILABLE | update NVIDIA driver; RTX 50-series → re-run setup with `-Cuda cu128` (delete `.venv` first) |
| `No module named 'infer'` / circular import in `train` / `WinError 2` loading audio | you started RVC without the launcher - use `run_webui.bat` |
| `'charmap' codec can't encode` | set `PYTHONIOENCODING=utf-8` (launchers do this) |
| `CUDA out of memory` during training | batch size 2, close other GPU apps |
| pip errors about `huggingface_hub` / `anyio` / `h11` | `transformers 4.49` needs `huggingface_hub<1.0`; never `pip install --upgrade huggingface_hub` in this venv |

---

## Licences
RVC: MIT. GTSinger: CC BY-NC-SA 4.0 (non-commercial) - models trained on it are for non-commercial use.
Only convert voices you have permission to use.
