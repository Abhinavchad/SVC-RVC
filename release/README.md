# SVC-RVC — on-device singing voice conversion (release 2026-11-30)

Turns a **dry vocal** (singing, no music) into one of the trained voices, **fully offline on an Android phone**
(RVC v2 + ONNX Runtime; tested on OnePlus CPH2691 / Snapdragon 8 Gen 3).

```
SVC-RVC_release/
├── SVC-RVC.apk            the app (Android 8+, arm64)
├── shared/                needed by EVERY voice — always import these two
│   ├── hubert_base.onnx   content features (99 MB)
│   └── fcpe.onnx          pitch tracker (23 MB)
├── voices/                one <voice>_gen.onnx (53 MB) + <voice>_gen.json per voice — import only the ones you want
├── test_vocals/           dry vocals to try (wav)
├── install_with_adb.bat   optional: installs APK + models over USB in one click
└── README.md
```

## Install — option A: no PC tools (easiest)
1. Copy `SVC-RVC.apk`, the `shared` folder and the voices you want (both `.onnx` **and** `.json`) to the phone
   (USB file transfer, Google Drive, ...). Copy `test_vocals` too if you like.
2. Open `SVC-RVC.apk` on the phone and install it (allow "Install unknown apps" for your file manager if asked).
3. Open the app → **Import model files** → select `hubert_base.onnx`, `fcpe.onnx` and the voice files. Repeat any time to add voices.

## Install — option B: one click over USB (needs adb)
1. Phone: Settings → About phone → tap *Build number* 7× → Developer options → **USB debugging** ON.
2. Install Android platform-tools on the PC (https://developer.android.com/tools/releases/platform-tools) and put `adb` on PATH
   (or have Android Studio installed).
3. Connect the phone, accept **"Allow USB debugging?"**, double-click `install_with_adb.bat`.
   It installs the app, copies the shared models + **all** voices + test vocals (Download folder) and opens the app.

## Use
1. **Voice**: pick from the list (every `<voice>_gen.onnx` that was imported).
2. **Pick audio file**: a *dry* vocal — wav / mp3 / m4a / flac. Reverb or music in the input makes the result worse.
3. **Pitch shift** (semitones):

   | Target voice | Female input | Male input |
   |---|---|---|
   | singerA_*, csd_*, richa_* (female) | 0 | +12 |
   | kenn_* (male) | −12 | 0 |
   The shift depends on the **input singer vs the target voice**, not on the model: same range = 0, male to female = +12, female to male = -12 (one octave keeps the melody notes). These are starting points: if the result sounds strained, try a few semitones either way (e.g. KENN sings higher than he speaks, so -5 to -7 can suit female inputs better, in a different key).
4. **Convert**. Output: `/sdcard/Android/data/com.svcrvc.app/files/Music/<input>_<voice>_p<pitch>.wav` (play / share from the app).
   Speed on Snapdragon 8 Gen 3: about real time (RTF ≈ 1.2). Long songs are split automatically.

## The voices
Names are `<target>_<training data>_e<epochs>`. All are RVC v2, 40 kHz, fine-tuned from the official pretrained base.

| Voice | Trained on | Notes |
|---|---|---|
| `singerA_30min_e40` | GTSinger EN-Alto-1, 30 min singing | original model |
| `singerA_10min_e40` / `_e80` / `_e120` | 10 min singing | e120 = best held-out score of all singerA subsets |
| `singerA_5min_e20` / `_e40` | 5 min singing | e40 ≈ as good as 30 min |
| `singerA_2p5min_e40` / `_e80` / `_e120` | 2.5 min singing | still close to 10 min |
| `singerA_1min_e40` / `_e80` / `_e120` | 1 min singing | first clear drop; e40 best, e120 overfits |
| `singerA_speech10min_e40` / `_e80` / `_e120` | 10 min of singerA **speech** | speech-only training also works for singing |
| `csd_10min_e40` | CSD (KAIST) female pop singer, 10 min | a non-GTSinger target |
| **`richa_denoised_e40`** (recommended), `richa_denoised_e20` | Richa, 6.6 min of 2 song covers, denoised | hiss removed |
| `richa_noisy_e40` / `_e80` / `_e120` | same audio, not denoised | carries the recording hiss; more epochs = more hiss |
| **`kenn_speech4p7min_e40`** (recommended), `kenn_speech4p7min_e20` | NUS-48E male singer KENN, 4.7 min of **speech only** | rebuilds his real singing at 0.905 similarity |

`voices/voices.json` lists every voice with its source checkpoint.
Full results (method, metrics, audio examples): https://claude.ai/artifact/XktwvdfCnCobffbYr9F622

## Notes
- **No feature index on the phone.** RVC's retrieval index (`index_rate`) is a PC-only option; in our tests it changed
  similarity by ≤ 0.02 and sometimes slurred lyrics, so the app runs with index 0.
- Pitch on the phone uses **FCPE** (`fcpe.onnx`, small and fast); the voices were trained with RMVPE pitch. On clean vocals the two agree closely.
- What RVC changes is the **timbre**; phrasing, vibrato and accent come from the input singer.
- Datasets: GTSinger (CC BY-NC-SA 4.0), CSD (CC BY-NC-SA 4.0), NUS-48E (CC BY 4.0); Richa's recordings were provided with her consent. **Research / personal use only.**
