r"""Clean dry-vocal recordings for RVC training (does NOT slice - RVC's preprocess does that).
  - mono, resample, remove DC offset
  - trim leading/trailing silence, drop clips < 1 s
  - peak-normalise to -1 dBFS
Usage (via run_py.bat):
  run_py.bat scripts\prepare_dataset.py --src datasets\raw\GTSinger\English\SINGER --dst datasets\target_voice\singerA
"""
import argparse, random, sys
from pathlib import Path
import numpy as np, soundfile as sf, librosa

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True)
ap.add_argument("--dst", required=True)
ap.add_argument("--sr", type=int, default=40000, help="40000 (default) or 48000 - match what you train at")
ap.add_argument("--top-db", type=float, default=40.0, help="silence threshold for trimming")
ap.add_argument("--shuffle", action="store_true", help="random file order (seed 0) so --max-minutes samples all subfolders evenly")
ap.add_argument("--max-minutes", type=float, default=0, help="stop after this much audio (0 = no limit)")
a = ap.parse_args()

src, dst = Path(a.src), Path(a.dst)
dst.mkdir(parents=True, exist_ok=True)
exts = {".wav", ".flac", ".mp3", ".ogg", ".m4a"}
files = sorted(p for p in src.rglob("*") if p.suffix.lower() in exts)
if not files:
    sys.exit(f"No audio files found under {src}")
if a.shuffle:
    random.Random(0).shuffle(files)

total, kept = 0.0, 0
for i, p in enumerate(files):
    try:
        y, _ = librosa.load(p, sr=a.sr, mono=True)
    except Exception as e:
        print("skip", p.name, e); continue
    y = y - np.mean(y)
    y, _ = librosa.effects.trim(y, top_db=a.top_db)
    if len(y) < a.sr:      # < 1 s
        continue
    peak = np.max(np.abs(y)) or 1.0
    y = y / peak * 10 ** (-1 / 20)
    sf.write(dst / f"{i:05d}_{p.stem}.wav", y, a.sr, subtype="PCM_16")
    total += len(y) / a.sr; kept += 1
    if a.max_minutes and total >= a.max_minutes * 60:
        break

print(f"Kept {kept}/{len(files)} files = {total/60:.1f} min at {a.sr} Hz -> {dst}")
if total < 600:
    print("WARNING: under 10 minutes; RVC recommends at least ~10 min, 20-30 min is better for singing.")
