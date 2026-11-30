r"""Experiment: fine-tune on only 5 min of singerA singing, 40 epochs, then score with the conversion-strength metric.

    run_py.bat scripts\five_min_experiment.py               # subset + train + convert + score
    run_py.bat scripts\five_min_experiment.py --skip-train  # only convert + score

Subset = first files of the 10-min subset until 5.0 min (so 5 min is nested in 10 min, which is nested in 30 min).
Converts alto2 (pitch 0) and tenor1 (+12) with singerA5 at e20 and e40, index 0 and 0.75, protect 0.33.
Scores exactly as scripts/conversion_strength_test.py (same 40-clip centroid, seed 0): sim_target, sim_input, gain, wer.
Writes outputs/exp_5min/<label>/<clip>.wav, results.csv, summary.json (includes training timing).
"""
import argparse, csv, glob, json, os, re, shutil, subprocess, sys, time
from pathlib import Path
import numpy as np, soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
RVC = ROOT / "RVC"; OUT = ROOT / "outputs" / "exp_5min"; OUT.mkdir(parents=True, exist_ok=True)
ap = argparse.ArgumentParser(); ap.add_argument("--skip-train", action="store_true"); ap.add_argument("--epochs", type=int, default=40); ap.add_argument("--minutes", type=float, default=5.0); ap.add_argument("--eval-epochs", default="20,40")
a = ap.parse_args()
env = dict(os.environ, PYTHONPATH=str(RVC), PYTHONSAFEPATH="1", PYTHONIOENCODING="utf-8",
           PATH=str(RVC) + os.pathsep + os.environ.get("PATH", ""))
SRC = ROOT / "datasets" / "target_voice" / "singerA"
TAG = f"{a.minutes:g}min".replace(".", "p")
DST = ROOT / "datasets" / "target_voice" / f"singerA_{TAG}"
NAME = f"singerA{TAG.replace('min', '')}m"
OUT = ROOT / "outputs" / f"exp_{TAG}"; OUT.mkdir(parents=True, exist_ok=True)

# 1 subset
if not DST.exists() or not any(DST.glob("*.wav")):
    DST.mkdir(parents=True, exist_ok=True)
    files = json.load(open(ROOT / "datasets" / "target_voice" / "singerA_10min_subset.json"))["files"]
    tot, chosen = 0.0, []
    for f in files:
        if tot >= a.minutes * 60: break
        tot += sf.info(str(SRC / f)).duration; chosen.append(f); shutil.copy(SRC / f, DST / f)
    json.dump({"source_folder": "singerA", "files": chosen, "total_sec": round(tot, 1)},
              open(ROOT / "datasets" / "target_voice" / f"singerA_{TAG}_subset.json", "w"), indent=1)
    print(f"{TAG} subset: {len(chosen)} files, {tot/60:.2f} min")

# 2 train
if not a.skip_train:
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "train_voice.py"), "--data", f"datasets/target_voice/singerA_{TAG}",
                        "--name", NAME, "--epochs", str(a.epochs)], env=env)
    if r.returncode: sys.exit("training failed")

def weight(name, ep):
    h = sorted(glob.glob(str(RVC / "assets" / "weights" / f"{name}_e{ep}_s*.pth"))); return Path(h[-1]).name if h else None
def index(name):
    h = sorted(glob.glob(str(RVC / "logs" / name / f"added_*_{name}_v2*.index"))); return h[-1] if h else None

clips = [("alto2.wav", 0), ("tenor1.wav", 12)]
runs = [(f"{TAG}_e{ep}_idx{ir}", ep, ir) for ep in [int(x) for x in a.eval_epochs.split(",")] for ir in (0, 0.75)]
ctime = {}
for label, ep, ir in runs:
    w = weight(NAME, ep)
    if not w: print("missing", label); continue
    d = OUT / label; d.mkdir(exist_ok=True)
    for c, p in clips:
        cmd = [sys.executable, "infer/cli.py", "--model", w, "--input", str(ROOT / "test_inputs" / c), "--output", str(d / c),
               "--pitch", str(p), "--f0-method", "rmvpe", "--index-rate", str(ir), "--protect", "0.33", "--overwrite"]
        ix = index(NAME)
        if ix and ir > 0: cmd += ["--index", ix]
        t = time.time(); subprocess.run(cmd, cwd=RVC, env=env, check=True); ctime[(label, c)] = round(time.time() - t, 1)

# 3 score (identical to conversion_strength_test.py)
import librosa, torch
from resemblyzer import VoiceEncoder, preprocess_wav
enc = VoiceEncoder(device="cuda" if torch.cuda.is_available() else "cpu")
emb = lambda p: enc.embed_utterance(preprocess_wav(str(p)))
cos = lambda x, y: float(np.dot(x, y) / np.linalg.norm(x) / np.linalg.norm(y))
tgt = sorted(SRC.glob("*.wav")); rng = np.random.default_rng(0)
tgt = [tgt[i] for i in rng.choice(len(tgt), size=min(40, len(tgt)), replace=False)]
centroid = np.mean([emb(p) for p in tgt], axis=0)
inp = {c: emb(ROOT / "test_inputs" / c) for c, _ in clips}
base = {c: cos(inp[c], centroid) for c, _ in clips}
from transformers import pipeline
asr = pipeline("automatic-speech-recognition", model="openai/whisper-small", device=0 if torch.cuda.is_available() else -1)
def words(p):
    y, _ = librosa.load(str(p), sr=16000, mono=True)
    t = asr({"raw": y, "sampling_rate": 16000}, generate_kwargs={"language": "english", "task": "transcribe"})["text"]
    return re.sub(r"[^a-z0-9' ]+", " ", t.lower()).split()
def wer(r, h):
    d = list(range(len(h) + 1))
    for i, x in enumerate(r, 1):
        prev, d[0] = d[0], i
        for j, y in enumerate(h, 1): prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (x != y))
    return d[-1] / max(len(r), 1)
refw = {c: words(ROOT / "test_inputs" / c) for c, _ in clips}
rows = [{"label": "INPUT (no conversion)", "clip": c, "sim_target": round(base[c], 4), "sim_input": 1.0, "gain": 0.0, "wer": 0.0, "convert_sec": None} for c, _ in clips]
for label, _, _ in runs:
    for c, _ in clips:
        o = OUT / label / c
        if not o.exists(): continue
        e = emb(o)
        rows.append({"label": label, "clip": c, "sim_target": round(cos(e, centroid), 4), "sim_input": round(cos(e, inp[c]), 4),
                     "gain": round(cos(e, centroid) - base[c], 4), "wer": round(wer(refw[c], words(o)), 3), "convert_sec": ctime.get((label, c))})
        print(rows[-1])
with open(OUT / "results.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
summary = {}
for lab in dict.fromkeys(r["label"] for r in rows):
    sub = [r for r in rows if r["label"] == lab]
    summary[lab] = {k: round(float(np.mean([r[k] for r in sub])), 4) for k in ("sim_target", "sim_input", "gain", "wer")}
tj = RVC / "logs" / NAME / "timing.json"
summary["training_timing"] = json.load(open(tj)) if tj.exists() else None
json.dump(summary, open(OUT / "summary.json", "w"), indent=2)
print("\nSUMMARY", json.dumps(summary, indent=2))
