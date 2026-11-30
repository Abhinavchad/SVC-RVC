r"""Build a self-contained release folder for the phone app: APK + shared models + every fine-tuned voice + test vocals + install scripts.
    run_py.bat scripts\build_release.py [--out ..\SVC-RVC_release]
Voices are exported with scripts/export_onnx.py (generator only, checked against PyTorch) and stored like the phone's singerA:
fp16 weights + fp32 compute (exports/w16 format). Already-exported voices are reused."""
import argparse, json, shutil, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; W = ROOT / "RVC" / "assets" / "weights"
sys.path.insert(0, str(ROOT / "scripts"))
from quantize_onnx import weights_fp16_storage
ap = argparse.ArgumentParser(); ap.add_argument("--out", default=str(ROOT.parent / "SVC-RVC_release")); a = ap.parse_args()
OUT = Path(a.out); (OUT / "voices").mkdir(parents=True, exist_ok=True); (OUT / "shared").mkdir(exist_ok=True); (OUT / "test_vocals").mkdir(exist_ok=True)
# (voice name in the app, checkpoint, description)
VOICES = [
    ("singerA_30min_e40", "singerA_e40_s6080.pth", "GTSinger EN-Alto-1, 30 min singing, 40 epochs (original phone model)"),
    ("singerA_10min_e40", "singerA10_e40_s2000.pth", "singerA, 10 min singing, 40 epochs"),
    ("singerA_10min_e80", "singerA10_e80_s4000.pth", "singerA, 10 min singing, 80 epochs"),
    ("singerA_10min_e120", "singerA10_e120_s6000.pth", "singerA, 10 min singing, 120 epochs (best held-out score of the singerA subsets)"),
    ("singerA_5min_e20", "singerA5_e20_s540.pth", "singerA, 5 min singing, 20 epochs"),
    ("singerA_5min_e40", "singerA5_e40_s1080.pth", "singerA, 5 min singing, 40 epochs"),
    ("singerA_2p5min_e40", "singerA2p5m_e40_s600.pth", "singerA, 2.5 min singing, 40 epochs"),
    ("singerA_2p5min_e80", "singerA2p5m_e80_s1200.pth", "singerA, 2.5 min singing, 80 epochs"),
    ("singerA_2p5min_e120", "singerA2p5m_e120_s1800.pth", "singerA, 2.5 min singing, 120 epochs"),
    ("singerA_1min_e40", "singerA1m_e40_s240.pth", "singerA, 1 min singing, 40 epochs (best of the 1-min models)"),
    ("singerA_1min_e80", "singerA1m_e80_s480.pth", "singerA, 1 min singing, 80 epochs"),
    ("singerA_1min_e120", "singerA1m_e120_s720.pth", "singerA, 1 min singing, 120 epochs (overfits)"),
    ("singerA_speech10min_e40", "singerAsp10_e40_s2160.pth", "singerA trained on 10 min of SPEECH, 40 epochs"),
    ("singerA_speech10min_e80", "singerAsp10_e80_s4320.pth", "singerA trained on 10 min of SPEECH, 80 epochs"),
    ("singerA_speech10min_e120", "singerAsp10_e120_s6480.pth", "singerA trained on 10 min of SPEECH, 120 epochs"),
    ("csd_10min_e40", "csd10_e40_s1800.pth", "CSD (KAIST) female pop singer, 10 min singing, 40 epochs"),
    ("richa_denoised_e40", "richa_dn_e40_s1160.pth", "Richa, 6.6 min singing, denoised, 40 epochs (RECOMMENDED Richa)"),
    ("richa_denoised_e20", "richa_dn_e20_s580.pth", "Richa, 6.6 min singing, denoised, 20 epochs"),
    ("richa_noisy_e40", "richa_e40_s1120.pth", "Richa, 6.6 min singing, original (hissy) audio, 40 epochs"),
    ("richa_noisy_e80", "richa_e80_s2240.pth", "Richa, original audio, 80 epochs (more hiss)"),
    ("richa_noisy_e120", "richa_e120_s3360.pth", "Richa, original audio, 120 epochs (more hiss)"),
    ("kenn_speech4p7min_e40", "nus_male_e40_s400.pth", "NUS-48E male singer KENN, 4.7 min of SPEECH only, 40 epochs (RECOMMENDED KENN)"),
    ("kenn_speech4p7min_e20", "nus_male_e20_s200.pth", "KENN, 4.7 min of speech only, 20 epochs"),
]
fp32 = ROOT / "exports" / "fp32"; done = []
for name, ckpt, desc in VOICES:
    dst = OUT / "voices" / f"{name}_gen.onnx"
    if not (W / ckpt).exists(): print("MISSING checkpoint", ckpt, "- skipped"); continue
    if not dst.exists():
        if not (fp32 / f"{name}_gen.onnx").exists():
            r = subprocess.run([sys.executable, str(ROOT / "scripts" / "export_onnx.py"), "--model", ckpt, "--name", name, "--skip-shared"])
            if r.returncode: print("EXPORT FAILED", name); continue
        weights_fp16_storage(fp32 / f"{name}_gen.onnx", dst); shutil.copy(fp32 / f"{name}_gen.json", OUT / "voices" / f"{name}_gen.json")
    done.append((name, ckpt, desc)); print(f"[{len(done)}/{len(VOICES)}] {name}", flush=True)
for f in ("hubert_base.onnx", "fcpe.onnx"): shutil.copy(ROOT / "exports" / "int8" / f, OUT / "shared" / f)
shutil.copy(ROOT / "android" / "app" / "build" / "outputs" / "apk" / "debug" / "app-debug.apk", OUT / "SVC-RVC.apk")
for f in ["test_inputs/alto2.wav", "test_inputs/alto2_breathy.wav", "test_inputs/tenor1.wav", "test_inputs/tenor1_falsetto.wav",
          "test_inputs_phone/taylor_love_story_vocals.wav", "test_inputs_phone/taylor_love_story_vocals_dereverbed.wav"]:
    if (ROOT / f).exists(): shutil.copy(ROOT / f, OUT / "test_vocals" / Path(f).name)
for f in (ROOT / "release").iterdir():
    if f.is_file(): shutil.copy(f, OUT / f.name)
json.dump([{"voice": n, "checkpoint": c, "description": d} for n, c, d in done], open(OUT / "voices" / "voices.json", "w"), indent=1)
print("release folder:", OUT)
