r"""Fine-tune RVC on a new singer from a folder of dry vocals, then test.
    run_py.bat scripts\new_singer_experiment.py --name richa --data datasets\target_voice\richa --heldout datasets\target_voice\richa_heldout --epochs 40 --eval-epochs 20,40
Tests: (A) convert test inputs (test_inputs/alto2 0, tenor1 +12, singerA 00174 0, CSD example 0, + any wav in test_inputs_<name>/, pitch 0)
with the model (index 0 and 0.5) and the untrained base; scores sim_target (Resemblyzer vs centroid of 10-s chunks of the
training audio), gain vs the input, WER (Whisper-small). (B) held-out real segments of the singer through model and base:
level-normalised log-mel L1 (dB, lower=better) and similarity to the original. Reference: held-out real segments vs centroid.
Outputs: outputs/exp_<name>/..., results_conversion.csv, results_heldout.csv, summary.json."""
import argparse, csv, glob, json, os, re, shutil, subprocess, sys
from pathlib import Path
import numpy as np, librosa
ROOT = Path(__file__).resolve().parent.parent; RVC = ROOT / "RVC"
ap = argparse.ArgumentParser(); ap.add_argument("--name", required=True); ap.add_argument("--data", required=True); ap.add_argument("--heldout", required=True)
ap.add_argument("--epochs", type=int, default=40); ap.add_argument("--eval-epochs", default="20,40"); ap.add_argument("--skip-train", action="store_true"); ap.add_argument("--shift", type=int, default=0, help="semitones added to the built-in inputs (e.g. -12 for a male target)"); a = ap.parse_args()
OUT = ROOT / "outputs" / f"exp_{a.name}"; OUT.mkdir(parents=True, exist_ok=True)
env = dict(os.environ, PYTHONPATH=str(RVC), PYTHONSAFEPATH="1", PYTHONIOENCODING="utf-8", PATH=str(RVC) + os.pathsep + os.environ.get("PATH", ""))
DATA = (ROOT / a.data).resolve(); HO = (ROOT / a.heldout).resolve()
if not a.skip_train:
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "train_voice.py"), "--data", str(DATA), "--name", a.name, "--epochs", str(a.epochs)], env=env)
    if r.returncode: sys.exit("training failed")
def weight(ep):
    h = sorted(glob.glob(str(RVC / "assets" / "weights" / f"{a.name}_e{ep}_s*.pth"))); return Path(h[-1]).name
ix = (sorted(glob.glob(str(RVC / "logs" / a.name / f"added_*_{a.name}_v2*.index"))) or [None])[-1]
BASE = "BASE_pretrained_v2_40k.pth"; eps = [int(x) for x in a.eval_epochs.split(",")]
SA = ROOT / "datasets" / "target_voice" / "singerA"
inputs = [(ROOT / "test_inputs" / "alto2.wav", 0 + a.shift), (ROOT / "test_inputs" / "tenor1.wav", 12 + a.shift), (next(SA.glob("00174_*.wav")), 0 + a.shift)]
csd = ROOT / "outputs" / "exp_csd" / "REAL_CSD_singer_example.wav"
if csd.exists(): inputs.append((csd, 0 + a.shift))
extra = ROOT / f"test_inputs_{a.name}"
if extra.exists(): inputs += [(p, int(re.search(r"__p(-?\d+)", p.stem).group(1)) if re.search(r"__p(-?\d+)", p.stem) else 0) for p in sorted(extra.glob("*.wav"))]
runs = [("BASE_untrained", BASE, 0)] + [(f"{a.name}_e{ep}_idx{ir}", weight(ep), ir) for ep in eps for ir in (0, 0.5)]
def conv(wt, src, dst, pitch, ir):
    if dst.exists(): return
    cmd = [sys.executable, "infer/cli.py", "--model", wt, "--input", str(src), "--output", str(dst), "--pitch", str(pitch),
           "--f0-method", "rmvpe", "--index-rate", str(ir), "--protect", "0.33", "--overwrite"]
    if ir > 0 and ix: cmd += ["--index", ix]
    subprocess.run(cmd, cwd=RVC, env=env, check=True)
for label, wt, ir in runs:
    d = OUT / label; d.mkdir(exist_ok=True)
    for src, p in inputs: conv(wt, src, d / src.name, p, ir)
recon = [("RECON_BASE", BASE)] + [(f"RECON_{a.name}_e{ep}", weight(ep)) for ep in eps]
for label, wt in recon:
    d = OUT / label; d.mkdir(exist_ok=True)
    for h in sorted(HO.glob("*.wav")): conv(wt, h, d / h.name, 0, 0)
import torch
from resemblyzer import VoiceEncoder, preprocess_wav
enc = VoiceEncoder(device="cuda" if torch.cuda.is_available() else "cpu")
emb = lambda p: enc.embed_utterance(preprocess_wav(str(p)) if not isinstance(p, np.ndarray) else p)
cos = lambda x, y: float(np.dot(x, y) / np.linalg.norm(x) / np.linalg.norm(y))
chunks = []
for p in sorted(DATA.glob("*.wav")):
    w = preprocess_wav(str(p)); chunks += [w[i:i + 160000] for i in range(0, len(w) - 160000, 160000)]
centroid = np.mean([enc.embed_utterance(c) for c in chunks], axis=0)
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
    e_in = emb(src); base = cos(e_in, centroid); rw = words(src)
    rowsA.append({"label": "INPUT", "clip": src.name, "sim_target": round(base, 4), "gain": 0.0, "wer": 0.0})
    for label, _, _ in runs:
        o = OUT / label / src.name; e = emb(o)
        rowsA.append({"label": label, "clip": src.name, "sim_target": round(cos(e, centroid), 4), "gain": round(cos(e, centroid) - base, 4), "wer": round(wer(rw, words(o)), 3)})
        print(rowsA[-1])
SR = 22050
def lm(p):
    y, _ = librosa.load(str(p), sr=SR, mono=True)
    return librosa.power_to_db(np.maximum(librosa.feature.melspectrogram(y=y, sr=SR, n_fft=1024, hop_length=256, n_mels=80), 1e-10)), \
           librosa.feature.rms(y=y, frame_length=1024, hop_length=256)[0]
rowsB = []
for h in sorted(HO.glob("*.wav")):
    rl, rr = lm(h); eh = emb(h)
    rowsB.append({"label": "REAL (reference)", "clip": h.name, "logmel_L1_levelnorm_dB": 0.0, "sim_ref": 1.0, "sim_target": round(cos(eh, centroid), 4)})
    for label, _ in recon:
        o = OUT / label / h.name; ol, _ = lm(o); k = min(rl.shape[1], ol.shape[1]); v = rr[:k] > 0.1 * rr[:k].max()
        A, B = rl[:, :k][:, v], ol[:, :k][:, v]; e = emb(o)
        rowsB.append({"label": label, "clip": h.name, "logmel_L1_levelnorm_dB": round(float(np.mean(np.abs((A - A.mean()) - (B - B.mean())))), 3),
                      "sim_ref": round(cos(e, eh), 4), "sim_target": round(cos(e, centroid), 4)})
        print(rowsB[-1])
for nm, rows in (("results_conversion.csv", rowsA), ("results_heldout.csv", rowsB)):
    with open(OUT / nm, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
def agg(rows, keys):
    return {lab: {k: round(float(np.mean([r[k] for r in rows if r["label"] == lab])), 4) for k in keys} for lab in dict.fromkeys(r["label"] for r in rows)}
tj = RVC / "logs" / a.name / "timing.json"
summ = {"conversion": agg(rowsA, ("sim_target", "gain", "wer")), "heldout": agg(rowsB, ("logmel_L1_levelnorm_dB", "sim_ref", "sim_target")),
        "training_timing": json.load(open(tj)) if tj.exists() else None}
json.dump(summ, open(OUT / "summary.json", "w"), indent=2); print(json.dumps(summ, indent=2))
