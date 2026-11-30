r"""After download_nus48e_fast.py: build the male-voice training set (speech only, up to 10 min) and held-out singing segments.
-> datasets/target_voice/nus_male/*.wav (his READ/speech files), datasets/target_voice/nus_male_heldout/*.wav (6 x 8 s of his SINGING),
   test_inputs_nus_male/ (Richa + Taylor clips, pitch -12 for female inputs), datasets/target_voice/nus_male_info.json"""
import json, shutil, sys, time
from pathlib import Path
import numpy as np, soundfile as sf, librosa
ROOT = Path(__file__).resolve().parent.parent; RAW = ROOT / "datasets" / "raw" / "NUS48E"
for _ in range(360):
    if (RAW / ".done").exists(): break
    time.sleep(10)
else: sys.exit("NUS-48E download not finished")
who = (RAW / ".done").read_text().strip(); S = RAW / who
TR = ROOT / "datasets" / "target_voice" / "nus_male"; HO = ROOT / "datasets" / "target_voice" / "nus_male_heldout"
TR.mkdir(parents=True, exist_ok=True); HO.mkdir(parents=True, exist_ok=True)
info = {"singer": who, "train": [], "train_sec": 0.0, "heldout": []}
tot = 0.0
for f in sorted((S / "read").glob("*.wav")):
    y, sr = sf.read(str(f)); y = y.mean(1) if y.ndim > 1 else y
    need = 600 - tot
    if need < 5: break
    y = y[: int(min(len(y) / sr, need) * sr)]; sf.write(str(TR / f"{who}_read_{f.stem}.wav"), y, sr, subtype="PCM_16")
    tot += len(y) / sr; info["train"].append(f.name)
info["train_sec"] = round(tot, 1)
segs = []
for f in sorted((S / "sing").glob("*.wav")):
    y, sr = sf.read(str(f)); y = y.mean(1) if y.ndim > 1 else y
    win = 8 * sr; e = [(np.sqrt(np.mean(y[i:i + win] ** 2)), i) for i in range(0, len(y) - win, sr)]
    for en, i in sorted(e, reverse=True)[:1]: segs.append((en, f, i, y, sr))
for k, (en, f, i, y, sr) in enumerate(sorted(segs, key=lambda t: -t[0])[:6]):
    n = f"{who}_sing_{f.stem}_{i // sr}s.wav"; sf.write(str(HO / n), y[i:i + 8 * sr], sr, subtype="PCM_16"); info["heldout"].append(n)
def stats(paths):
    f0s, db = [], []
    for p in paths:
        y, _ = librosa.load(str(p), sr=16000); f, v, _ = librosa.pyin(y, fmin=60, fmax=800, sr=16000); f0s += list(f[v])
        r = 20 * np.log10(librosa.feature.rms(y=y)[0] + 1e-9); db.append((np.percentile(r, 5), np.percentile(r, 95)))
    return round(float(np.median(f0s)), 1), [round(float(np.mean([d[0] for d in db])), 1), round(float(np.mean([d[1] for d in db])), 1)]
info["speech_median_f0_hz"], info["speech_floor_peak_db"] = stats(sorted(TR.glob("*.wav")))
info["singing_median_f0_hz"], _ = stats(sorted(HO.glob("*.wav")))
X = ROOT / "test_inputs_nus_male"; X.mkdir(exist_ok=True)
for src, dst in [(ROOT / "datasets/target_voice/richa_heldout/richa_heldout_0.wav", "richa_heldout_0__p-12.wav"),
                 (ROOT / "test_inputs_taylor_dry/taylor_dry_part02.wav", "taylor_dry_part02__p-12.wav"),
                 (ROOT / "test_inputs_taylor_dry/taylor_dry_part07.wav", "taylor_dry_part07__p-12.wav")]:
    if src.exists(): shutil.copy(src, X / dst)
json.dump(info, open(ROOT / "datasets/target_voice/nus_male_info.json", "w"), indent=1); print(json.dumps(info, indent=1))
