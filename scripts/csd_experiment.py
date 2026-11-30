r"""New target singer (not GTSinger): CSD female pop singer. Fine-tune on 10 min, 40 epochs, then test.

Data: songs en001a, en002a, ... (key 'a' only, so no song appears twice) until 10.0 min; the last song is cropped.
Held out completely: songs en049 and en050 (both keys) -> 6 test segments of 8 s.
Tests:
 A) conversion: alto2 (GTSinger, pitch 0), tenor1 (GTSinger, +12), singerA clip 00174 (pitch 0) -> CSD voice,
    with csd10 at index 0 / 0.75 and the untrained base as a control. Scores: sim_csd (Resemblyzer vs CSD centroid),
    gain vs the input's own sim_csd, sim_singerA (should DROP for the singerA input), WER (Whisper-small).
 B) ground truth: held-out CSD segments through csd10 and the base; log-mel L1 (dB) and similarity to the original.
Reference: held-out real CSD segments vs the CSD centroid. Outputs: outputs/exp_csd/..., results_*.csv, summary.json."""
import argparse, csv, glob, json, os, re, shutil, subprocess, sys, time
from pathlib import Path
import numpy as np, soundfile as sf, librosa
ROOT = Path(__file__).resolve().parent.parent; RVC = ROOT / "RVC"; OUT = ROOT / "outputs" / "exp_csd"; OUT.mkdir(parents=True, exist_ok=True)
ap = argparse.ArgumentParser(); ap.add_argument("--minutes", type=float, default=10); ap.add_argument("--epochs", type=int, default=40)
ap.add_argument("--skip-train", action="store_true"); a = ap.parse_args()
env = dict(os.environ, PYTHONPATH=str(RVC), PYTHONSAFEPATH="1", PYTHONIOENCODING="utf-8", PATH=str(RVC) + os.pathsep + os.environ.get("PATH", ""))
RAW = ROOT / "datasets" / "raw" / "CSD_english"
for _ in range(720):                      # wait up to 2 h for the download
    if (RAW / ".done").exists(): break
    time.sleep(10)
else: sys.exit("CSD not downloaded")
NAME = f"csd{a.minutes:g}"; DST = ROOT / "datasets" / "target_voice" / f"csd_{a.minutes:g}min"
songs = sorted(RAW.glob("en*.wav")); held = [s for s in songs if s.stem[:5] in ("en049", "en050")]
train_pool = [s for s in songs if s.stem.endswith("a") and s not in held]
if not DST.exists() or not any(DST.glob("*.wav")):
    DST.mkdir(parents=True, exist_ok=True); tot, used = 0.0, []
    for s in train_pool:
        y, sr = sf.read(str(s)); y = y.mean(axis=1) if y.ndim > 1 else y
        need = a.minutes * 60 - tot
        if need <= 1: break
        y = y[: int(min(len(y) / sr, need) * sr)]; sf.write(str(DST / s.name), y, sr); tot += len(y) / sr; used.append(s.name)
    json.dump({"files": used, "total_sec": round(tot, 1)}, open(DST.parent / f"csd_{a.minutes:g}min_subset.json", "w"), indent=1)
    print(f"CSD subset: {len(used)} songs, {tot/60:.2f} min")
# held-out segments
HO = OUT / "heldout_real"; HO.mkdir(exist_ok=True)
if not any(HO.glob("*.wav")):
    for s in [h for h in held if h.stem.endswith("a")]:
        y, sr = sf.read(str(s)); y = y.mean(axis=1) if y.ndim > 1 else y; d = len(y) / sr
        for k, frac in enumerate((0.2, 0.45, 0.7)):
            st = max(0, frac * d - 4); sf.write(str(HO / f"{s.stem}_seg{k}.wav"), y[int(st * sr): int((st + 8) * sr)], sr)
shutil.copy(sorted(HO.glob("*.wav"))[0], OUT / "REAL_CSD_singer_example.wav")
if not a.skip_train:
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "train_voice.py"), "--data", str(DST), "--name", NAME, "--epochs", str(a.epochs)], env=env)
    if r.returncode: sys.exit("training failed")
def weight(name, ep):
    h = sorted(glob.glob(str(RVC / "assets" / "weights" / f"{name}_e{ep}_s*.pth"))); return Path(h[-1]).name
ix = (sorted(glob.glob(str(RVC / "logs" / NAME / f"added_*_{NAME}_v2*.index"))) or [None])[-1]
W = weight(NAME, a.epochs); BASE = "BASE_pretrained_v2_40k.pth"
SA = ROOT / "datasets" / "target_voice" / "singerA"
inputs = [(ROOT / "test_inputs" / "alto2.wav", 0), (ROOT / "test_inputs" / "tenor1.wav", 12), (next(SA.glob("00174_*.wav")), 0)]
runs = [("BASE_untrained", BASE, 0), (f"csd{a.minutes:g}min_e{a.epochs}_idx0", W, 0), (f"csd{a.minutes:g}min_e{a.epochs}_idx0.75", W, 0.75)]
def conv(wt, src, dst, pitch, ir):
    if dst.exists(): return
    cmd = [sys.executable, "infer/cli.py", "--model", wt, "--input", str(src), "--output", str(dst), "--pitch", str(pitch),
           "--f0-method", "rmvpe", "--index-rate", str(ir), "--protect", "0.33", "--overwrite"]
    if ir > 0 and ix: cmd += ["--index", ix]
    subprocess.run(cmd, cwd=RVC, env=env, check=True)
for label, wt, ir in runs:
    d = OUT / label; d.mkdir(exist_ok=True)
    for src, p in inputs: conv(wt, src, d / src.name, p, ir)
for label, wt in [("RECON_BASE", BASE), ("RECON_csd", W)]:
    d = OUT / label; d.mkdir(exist_ok=True)
    for h in sorted(HO.glob("*.wav")): conv(wt, h, d / h.name, 0, 0)
# scoring
import torch
from resemblyzer import VoiceEncoder, preprocess_wav
enc = VoiceEncoder(device="cuda" if torch.cuda.is_available() else "cpu")
emb = lambda p: enc.embed_utterance(preprocess_wav(str(p)))
cos = lambda x, y: float(np.dot(x, y) / np.linalg.norm(x) / np.linalg.norm(y))
c_csd = np.mean([emb(p) for p in sorted(DST.glob("*.wav"))], axis=0)
sa = sorted(SA.glob("*.wav")); rng = np.random.default_rng(0)
c_sa = np.mean([emb(sa[i]) for i in rng.choice(len(sa), 40, replace=False)], axis=0)
from transformers import pipeline
asr = pipeline("automatic-speech-recognition", model="openai/whisper-small", device=0 if torch.cuda.is_available() else -1)
def words(p):
    y, _ = librosa.load(str(p), sr=16000, mono=True)
    return re.sub(r"[^a-z0-9' ]+", " ", asr({"raw": y, "sampling_rate": 16000}, generate_kwargs={"language": "english", "task": "transcribe"})["text"].lower()).split()
def wer(r, h):
    d = list(range(len(h) + 1))
    for i, x in enumerate(r, 1):
        prev, d[0] = d[0], i
        for j, y in enumerate(h, 1): prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (x != y))
    return d[-1] / max(len(r), 1)
rowsA = []
for src, _ in inputs:
    e_in = emb(src); base = cos(e_in, c_csd); rw = words(src)
    rowsA.append({"label": "INPUT", "clip": src.name, "sim_csd": round(base, 4), "gain": 0.0, "sim_singerA": round(cos(e_in, c_sa), 4), "wer": 0.0})
    for label, _, _ in runs:
        o = OUT / label / src.name; e = emb(o)
        rowsA.append({"label": label, "clip": src.name, "sim_csd": round(cos(e, c_csd), 4), "gain": round(cos(e, c_csd) - base, 4),
                      "sim_singerA": round(cos(e, c_sa), 4), "wer": round(wer(rw, words(o)), 3)})
        print(rowsA[-1])
SR = 22050
def lm(p):
    y, _ = librosa.load(str(p), sr=SR, mono=True)
    return librosa.power_to_db(np.maximum(librosa.feature.melspectrogram(y=y, sr=SR, n_fft=1024, hop_length=256, n_mels=80), 1e-10)), \
           librosa.feature.rms(y=y, frame_length=1024, hop_length=256)[0]
rowsB = []
for h in sorted(HO.glob("*.wav")):
    rl, rr = lm(h); eh = emb(h)
    rowsB.append({"label": "REAL (reference)", "clip": h.name, "logmel_L1_dB": 0.0, "sim_ref": 1.0, "sim_csd": round(cos(eh, c_csd), 4)})
    for label in ("RECON_BASE", "RECON_csd"):
        o = OUT / label / h.name; ol, _ = lm(o); k = min(rl.shape[1], ol.shape[1]); v = rr[:k] > 0.1 * rr[:k].max(); e = emb(o)
        rowsB.append({"label": label, "clip": h.name, "logmel_L1_dB": round(float(np.mean(np.abs(rl[:, :k] - ol[:, :k])[:, v])), 3),
                      "sim_ref": round(cos(e, eh), 4), "sim_csd": round(cos(e, c_csd), 4)})
        print(rowsB[-1])
for nm, rows in (("results_conversion.csv", rowsA), ("results_heldout.csv", rowsB)):
    with open(OUT / nm, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
def agg(rows, keys):
    return {lab: {k: round(float(np.mean([r[k] for r in rows if r["label"] == lab])), 4) for k in keys} for lab in dict.fromkeys(r["label"] for r in rows)}
tj = RVC / "logs" / NAME / "timing.json"
summ = {"conversion": agg(rowsA, ("sim_csd", "gain", "sim_singerA", "wer")), "heldout": agg(rowsB, ("logmel_L1_dB", "sim_ref", "sim_csd")),
        "training_timing": json.load(open(tj)) if tj.exists() else None}
json.dump(summ, open(OUT / "summary.json", "w"), indent=2); print(json.dumps(summ, indent=2))
