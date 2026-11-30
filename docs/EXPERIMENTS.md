# Experiments (Nov 2026) — scripts and how to rerun them

All scripts run on Windows from the repo root with `run_py.bat scripts\<script>.py ...`; each has a matching one-click `.bat`.
Results, numbers and audio are in the project report (https://claude.ai/artifact/XktwvdfCnCobffbYr9F622).

| Question | Script | One-click |
|---|---|---|
| Headless training with stage timing | `scripts/train_voice.py` | – |
| 10 min vs 30 min of singing | `scripts/data_size_experiment.py` | `run_data_size_experiment.bat` |
| 10 min of **speech** as training data | `scripts/speech_experiment.py` | `run_speech_experiment.bat` |
| Conversion strength vs input + index/protect sweep + untrained-base control | `scripts/conversion_strength_test.py` | `run_strength_test.bat` |
| 5 / 2.5 / 1 min of singing (`--minutes --epochs --eval-epochs`) | `scripts/five_min_experiment.py` | `run_5min_experiment.bat`, `run_2p5min_experiment.bat` |
| Ground truth on held-out real clips (log-mel L1, similarity) | `scripts/reconstruction_test.py` | `run_recon_test.bat` |
| New target singer from a folder (+ held-out test, `--shift` for male targets) | `scripts/new_singer_experiment.py` | `run_richa.bat`, `run_richa_dn.bat` |
| CSD (KAIST) non-GTSinger target | `scripts/csd_experiment.py`, `download_csd_fast.py` | `run_1min_and_csd.bat` |
| NUS-48E male singer, speech only | `scripts/download_nus48e_fast.py`, `prep_nus_male.py` | `run_taylor_sweep_and_male.bat` |
| Convert a folder with one model (`__p<N>` in a file name = pitch) | `scripts/convert_folder.py` | `run_richa_convert.bat` |
| Phone export of one voice (fp16 storage, fp32 compute) + adb push | `scripts/fp16_gen.py`, `android/push_voice.ps1` | `export_richa_to_phone.bat`, `push_richa_to_phone.bat` |
| Release folder: APK + shared models + all voices + README + adb installer | `scripts/build_release.py`, `release/` | `build_release.bat` |

`download_csd_fast.py` / `download_nus48e_fast.py` read only the needed files out of a remote zip with HTTP range requests
(Zenodo throttles single connections to ~70 KB/s). Datasets, weights, outputs and exports stay out of git (see `.gitignore`).
