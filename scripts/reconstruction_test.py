r"""Ground-truth quality test: convert REAL singerA clips that the small models never trained on, and compare
each output to the original recording (the ideal output). RVC keeps timing and pitch, so frames line up 1:1.

Clips: singerA files 00170..00175 (not in the 2.5/5/10-min subsets; the 30-min model DID train on them).
Models: BASE (untrained), 2.5 min e40/e80/e120, 5 min e40, 10 min e120, 30 min e40 (seen = upper bound).
All index rate 0 (no retrieval, so no leak from the 30-min index), protect 0.33, pitch 0, RMVPE.
Metrics (lower = closer to the real singer): MCD (dB, mel-cepstral distortion), logmel_L1 (dB); plus
sim_ref (Resemblyzer similarity to the original clip, higher = better).
Writes outputs/exp_recon/<label>/<clip>.wav, results.csv, summary.json.
"""
import csv, glob, json, os, subprocess, sys, time
from pathlib import Path
import numpy as np, librosa
ROOT = Path(__file__).resolve().parent.parent; RVC = ROOT / "RVC"; OUT = ROOT / "outputs" / "exp_recon"; OUT.mkdir(parents=True, exist_ok=True)
env = dict(os.environ, PYTHONPATH=str(RVC), PYTHONSAFEPATH="1", PYTHONIOENCODING="utf-8", PATH=str(RVC) + os.pathsep + os.environ.get("PATH", ""))
SRC = ROOT / "datasets" / "target_voice" / "singerA"
clips = sorted(SRC.glob("0017[0-5]_*.wav"))
for sub in ["singerA_1min", "singerA_2p5min", "singerA_5min", "singerA_10min"]:
    assert not any((ROOT / "datasets" / "target_voice" / sub / c.name).exists() for c in clips), "clip leak into " + sub
def w(pat):
    h = sorted(glob.glob(str(RVC / "assets" / "weights" / pat))); return Path(h[-1]).name
models = [("BASE_untrained", "BASE_pretrained_v2_40k.pth"), ("2.5min_e40", w("singerA2p5m_e40_s*.pth")), ("2.5min_e80", w("singerA2p5m_e80_s*.pth")),
          ("2.5min_e120", w("singerA2p5m_e120_s*.pth")), ("5min_e40", w("singerA5_e40_s*.pth")), ("10min_e120", w("singerA10_e120_s*.pth")),
          ("30min_e40_SEEN", w("singerA_e40_s*.pth"))]
if glob.glob(str(RVC / "assets" / "weights" / "singerA1m_e120_s*.pth")):
    models[1:1] = [("1min_e40", w("singerA1m_e40_s*.pth")), ("1min_e80", w("singerA1m_e80_s*.pth")), ("1min_e120", w("singerA1m_e120_s*.pth"))]
for label, wt in models:
    d = OUT / label; d.mkdir(exist_ok=True)
    for c in clips:
        if (d / c.name).exists(): continue
        subprocess.run([sys.executable, "infer/cli.py", "--model", wt, "--input", str(c), "--output", str(d / c.name), "--pitch", "0",
                        "--f0-method", "rmvpe", "--index-rate", "0", "--protect", "0.33", "--overwrite"], cwd=RVC, env=env, check=True)
import torch
from resemblyzer import VoiceEncoder, preprocess_wav
enc = VoiceEncoder(device="cuda" if torch.cuda.is_available() else "cpu")
emb = lambda p: enc.embed_utterance(preprocess_wav(str(p)))
SR = 22050
def feats(p):
    y, _ = librosa.load(str(p), sr=SR, mono=True)
    m = librosa.feature.melspectrogram(y=y, sr=SR, n_fft=1024, hop_length=256, n_mels=80, fmin=0, fmax=11025)
    lm = librosa.power_to_db(np.maximum(m, 1e-10))
    mc = librosa.feature.mfcc(S=lm, n_mfcc=25)[1:]
    return lm, mc, librosa.feature.rms(y=y, frame_length=1024, hop_length=256)[0]
rows = []
for c in clips:
    rl, rc, rr = feats(c); re_ = emb(c)
    for label, _ in models:
        o = OUT / label / c.name
        ol, oc, _ = feats(o); k = min(rl.shape[1], ol.shape[1])
        voiced = rr[:k] > 0.1 * rr[:k].max()          # ignore silence
        mcd = (10 / np.log(10)) * np.sqrt(2) * np.mean(np.sqrt(np.sum((rc[:, :k] - oc[:, :k]) ** 2, axis=0))[voiced])
        l1 = float(np.mean(np.abs(rl[:, :k] - ol[:, :k])[:, voiced]))
        e = emb(o); sim = float(np.dot(e, re_) / np.linalg.norm(e) / np.linalg.norm(re_))
        rows.append({"model": label, "clip": c.name, "MCD_dB": round(float(mcd), 3), "logmel_L1_dB": round(l1, 3), "sim_ref": round(sim, 4)})
        print(rows[-1])
with open(OUT / "results.csv", "w", newline="") as fh:
    cw = csv.DictWriter(fh, fieldnames=list(rows[0])); cw.writeheader(); cw.writerows(rows)
summ = {}
for label, _ in models:
    sub = [r for r in rows if r["model"] == label]
    summ[label] = {k: [round(float(np.mean([r[k] for r in sub])), 3), round(float(np.std([r[k] for r in sub])), 3)] for k in ("MCD_dB", "logmel_L1_dB", "sim_ref")}
json.dump(summ, open(OUT / "summary.json", "w"), indent=2); print(json.dumps(summ, indent=2))
