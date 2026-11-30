r"""Experiment 2: train singerA on 10 min of SPEECH, test on SINGING (PC only).

    run_py.bat scripts\speech_experiment.py

1. downloads singerA's (GTSinger EN-Alto-1) Paired_Speech_Group recordings (same person, the songs' lyrics spoken);
2. builds datasets/target_voice/singerA_speech10 (10 min, cleaned like the singing set);
3. WAITS until experiment 1 (run_data_size_experiment) has written outputs/exp_data_size/summary.json, so the
   two trainings never share the GPU;
4. trains `singerAsp10` with scripts/train_voice.py, same settings, 120 epochs (timed);
5. converts the same singing test clips with the speech model at e40/e80/e120 and scores them next to the
   singing models (30-min e40 and 10-min-singing e120, reused from experiment 1):
   outputs/exp_speech/results.csv + summary.json.
"""
import argparse, csv, glob, json, os, re, shutil, subprocess, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RVC = ROOT / "RVC"
OUT = ROOT / "outputs" / "exp_speech"
ap = argparse.ArgumentParser()
ap.add_argument("--skip-train", action="store_true")
ap.add_argument("--epochs", type=int, default=120)
ap.add_argument("--no-asr", action="store_true")
ap.add_argument("--no-wait", action="store_true")
a = ap.parse_args()
env = dict(os.environ, PYTHONPATH=str(RVC), PYTHONSAFEPATH="1", PYTHONIOENCODING="utf-8",
           PATH=str(RVC) + os.pathsep + os.environ.get("PATH", ""))
OUT.mkdir(parents=True, exist_ok=True)
PY = sys.executable
RAW = ROOT / "datasets" / "raw" / "GTSinger"
SPEECH_FLAT = ROOT / "datasets" / "raw" / "EN-Alto-1_speech"
DATA = ROOT / "datasets" / "target_voice" / "singerA_speech10"

if not a.skip_train:
    # 1 download speech (the downloader skips speech by default, so override the exclude)
    if not list(RAW.glob("English/EN-Alto-1/*/*/Paired_Speech_Group/*.wav")):
        subprocess.run([PY, str(ROOT / "scripts" / "download_gtsinger.py"), "--include",
                        "English/EN-Alto-1/*/*/Paired_Speech_Group/*.wav", "--exclude", "__nothing__"], env=env, check=True)
    files = sorted(RAW.glob("English/EN-Alto-1/*/*/Paired_Speech_Group/*.wav"))
    print(len(files), "speech files found")
    if not files: sys.exit("no speech files downloaded")
    # 2 flatten (unique names) and clean to 10 min
    SPEECH_FLAT.mkdir(parents=True, exist_ok=True)
    for f in files:
        dst = SPEECH_FLAT / f"{f.parts[-4]}__{f.parts[-3].replace(' ', '_')}__{f.name}"
        if not dst.exists(): shutil.copy(f, dst)
    if not (DATA.exists() and any(DATA.glob("*.wav"))):
        subprocess.run([PY, str(ROOT / "scripts" / "prepare_dataset.py"), "--src", str(SPEECH_FLAT), "--dst", str(DATA),
                        "--max-minutes", "10", "--shuffle"], env=env, check=True)
    # 3 wait for experiment 1
    flag = ROOT / "outputs" / "exp_data_size" / "summary.json"
    while not a.no_wait and not flag.exists():
        print(time.strftime("%H:%M"), "waiting for experiment 1 to finish (outputs/exp_data_size/summary.json)...", flush=True)
        time.sleep(120)
    # 4 train
    r = subprocess.run([PY, str(ROOT / "scripts" / "train_voice.py"), "--data", str(DATA), "--name", "singerAsp10",
                        "--epochs", str(a.epochs)], env=env)
    if r.returncode: sys.exit("training failed")

def weight(name, epoch):
    hits = sorted(glob.glob(str(RVC / "assets" / "weights" / f"{name}_e{epoch}_s*.pth")))
    return Path(hits[-1]).name if hits else None
def index(name):
    hits = sorted(glob.glob(str(RVC / "assets" / "indices" / f"added_*_{name}_v2*.index"))) or \
           sorted(glob.glob(str(RVC / "logs" / name / f"added_*_{name}_v2*.index")))
    return hits[-1] if hits else None

models = [("30min_sing_e40", "singerA", 40), ("10min_sing_e120", "singerA10", 120), ("10min_speech_e40", "singerAsp10", 40), ("10min_speech_e80", "singerAsp10", 80), ("10min_speech_e120", "singerAsp10", 120)]
REUSE = {"30min_sing_e40": "30min_e40", "10min_sing_e120": "10min_e120"}  # already converted by the data-size experiment
inputs = sorted((ROOT / "test_inputs").glob("*.wav"))
conv_time = {}
# 2 convert
for label, name, ep in models:
    prev = ROOT / "outputs" / "exp_data_size" / REUSE.get(label, "-")
    if label in REUSE and prev.exists() and any(prev.glob("*.wav")):
        d = OUT / label; d.mkdir(exist_ok=True)
        for f in inputs:
            if (prev / f.name).exists(): shutil.copy(prev / f.name, d / f.name)
        print("reused", label, "from", prev); continue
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
t10 = RVC / "logs" / "singerAsp10" / "timing.json"
summary["training_timing_speech10"] = json.load(open(t10)) if t10.exists() else None
json.dump(summary, open(OUT / "summary.json", "w"), indent=2)
print("\nSUMMARY", json.dumps(summary, indent=2))
