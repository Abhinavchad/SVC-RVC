r"""Experiment: does 10 min of singing give the same quality as 30 min?  (PC only)

    run_py.bat scripts\data_size_experiment.py                 # train singerA10 + convert + score
    run_py.bat scripts\data_size_experiment.py --skip-train    # only convert + score (models exist)

1. trains `singerA10` on datasets/target_voice/singerA_10min (a 10.0-min subset of singerA's 30.1 min)
   with scripts/train_voice.py, same settings as singerA, to 120 epochs (timed);
2. converts every clip in test_inputs/ with each model below (PyTorch RVC CLI, RMVPE, index 0.5 with the
   model's own index, +12 semitones for files starting with 'tenor'), timing each conversion;
3. scores each output: sim_target (speaker similarity to singerA's real voice, Resemblyzer, higher=better),
   f0_cents (melody kept vs the input, after the pitch shift; lower=better), wer (Whisper-small transcript
   of output vs of input; lower=better);
4. writes outputs/exp_data_size/results.csv + summary.json.
Models compared: singerA_e40 (30 min, 6,080 steps) vs singerA10 at e40 (same epochs) and e120 (about the
same number of training steps), plus e80.
"""
import argparse, csv, glob, json, os, re, subprocess, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RVC = ROOT / "RVC"
OUT = ROOT / "outputs" / "exp_data_size"
ap = argparse.ArgumentParser()
ap.add_argument("--skip-train", action="store_true")
ap.add_argument("--epochs", type=int, default=120)
ap.add_argument("--no-asr", action="store_true")
a = ap.parse_args()
env = dict(os.environ, PYTHONPATH=str(RVC), PYTHONSAFEPATH="1", PYTHONIOENCODING="utf-8",
           PATH=str(RVC) + os.pathsep + os.environ.get("PATH", ""))
OUT.mkdir(parents=True, exist_ok=True)

# 1 train
if not a.skip_train:
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "train_voice.py"), "--data", "datasets/target_voice/singerA_10min",
                        "--name", "singerA10", "--epochs", str(a.epochs)], env=env)
    if r.returncode: sys.exit("training failed")

def weight(name, epoch):
    hits = sorted(glob.glob(str(RVC / "assets" / "weights" / f"{name}_e{epoch}_s*.pth")))
    return Path(hits[-1]).name if hits else None
def index(name):
    hits = sorted(glob.glob(str(RVC / "assets" / "indices" / f"added_*_{name}_v2*.index"))) or \
           sorted(glob.glob(str(RVC / "logs" / name / f"added_*_{name}_v2*.index")))
    return hits[-1] if hits else None

models = [("30min_e40", "singerA", 40), ("10min_e40", "singerA10", 40), ("10min_e80", "singerA10", 80), ("10min_e120", "singerA10", 120)]
inputs = sorted((ROOT / "test_inputs").glob("*.wav"))
conv_time = {}
# 2 convert
for label, name, ep in models:
    w = weight(name, ep)
    if not w:
        print("missing weights for", label, "- skipped"); continue
    d = OUT / label; d.mkdir(exist_ok=True)
    for f in inputs:
        pitch = 12 if f.name.startswith("tenor") else 0
        cmd = [sys.executable, "infer/cli.py", "--model", w, "--input", str(f), "--output", str(d / f.name),
               "--pitch", str(pitch), "--f0-method", "rmvpe", "--index-rate", "0.5", "--overwrite"]
        ix = index(name)
        if ix: cmd += ["--index", ix]
        t = time.time(); subprocess.run(cmd, cwd=RVC, env=env, check=True)
        conv_time[(label, f.name)] = round(time.time() - t, 2)

# 3 score
import librosa, parselmouth, torch
from resemblyzer import VoiceEncoder, preprocess_wav
enc = VoiceEncoder(device="cuda" if torch.cuda.is_available() else "cpu")
tgt_files = sorted((ROOT / "datasets" / "target_voice" / "singerA").glob("*.wav"))
rng = np.random.default_rng(0)
tgt_files = [tgt_files[i] for i in rng.choice(len(tgt_files), size=min(40, len(tgt_files)), replace=False)]
centroid = np.mean([enc.embed_utterance(preprocess_wav(str(p))) for p in tgt_files], axis=0)
centroid /= np.linalg.norm(centroid)

def f0(path):
    y, sr = librosa.load(str(path), sr=16000, mono=True)
    return parselmouth.Sound(y, sr).to_pitch_ac(time_step=0.01, pitch_floor=60, pitch_ceiling=1200).selected_array["frequency"]
def cents(inp, out, shift):
    a_, b_ = f0(inp), f0(out); k = min(len(a_), len(b_)); a_, b_ = a_[:k], b_[:k]
    m = (a_ > 0) & (b_ > 0)
    if m.sum() < 20: return float("nan")
    c = 1200 * np.log2(b_[m] / a_[m]) - 100 * shift
    return float(np.sqrt(np.mean(c ** 2)))

asr = None
if not a.no_asr:
    from transformers import pipeline
    asr = pipeline("automatic-speech-recognition", model="openai/whisper-small", device=0 if torch.cuda.is_available() else -1)
def words(path):
    y, _ = librosa.load(str(path), sr=16000, mono=True)
    t = asr({"raw": y, "sampling_rate": 16000}, generate_kwargs={"language": "english", "task": "transcribe"})["text"]
    return re.sub(r"[^a-z0-9' ]+", " ", t.lower()).split()
def wer(ref, hyp):
    d = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, d[0] = d[0], i
        for j, h in enumerate(hyp, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (r != h))
    return d[-1] / max(len(ref), 1)

ref_words = {f.name: words(f) for f in inputs} if asr else {}
rows = []
for label, name, ep in models:
    for f in inputs:
        o = OUT / label / f.name
        if not o.exists(): continue
        e = enc.embed_utterance(preprocess_wav(str(o)))
        row = {"model": label, "clip": f.name,
               "sim_target": round(float(np.dot(e, centroid) / np.linalg.norm(e)), 4),
               "f0_cents": round(cents(f, o, 12 if f.name.startswith("tenor") else 0), 1),
               "wer": round(wer(ref_words[f.name], words(o)), 3) if asr else None,
               "convert_sec": conv_time.get((label, f.name)),
               "audio_sec": round(librosa.get_duration(path=str(o)), 2)}
        rows.append(row); print(row)
with open(OUT / "results.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
summary = {}
for label, _, _ in models:
    sub = [r for r in rows if r["model"] == label]
    if sub:
        summary[label] = {k: round(float(np.nanmean([r[k] for r in sub if r[k] is not None])), 4)
                          for k in ["sim_target", "f0_cents", "wer"] if any(r[k] is not None for r in sub)}
t10 = RVC / "logs" / "singerA10" / "timing.json"
summary["training_timing_10min"] = json.load(open(t10)) if t10.exists() else None
json.dump(summary, open(OUT / "summary.json", "w"), indent=2)
print("\nSUMMARY", json.dumps(summary, indent=2))
