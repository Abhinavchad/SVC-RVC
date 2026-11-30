r"""How strongly does each model turn the input voice into singerA?  (PC, conversions only, ~15 min)

    run_py.bat scripts\conversion_strength_test.py

Clips: test_inputs/alto2.wav (pitch 0) and tenor1.wav (+12).
Models: singerA_e40 (30 min singing), singerA10_e120 (10 min singing), singerAsp10_e80 (10 min speech),
        and BASE = RVC's pretrained v2 40k generator with NO fine-tuning (speaker 0) as the control.
Settings: index rate 0 / 0.5 / 0.75 / 1.0 with protect 0.33, plus protect 0.5 at index 0.75 and 1.0.
Scores (Resemblyzer speaker embeddings, Whisper-small):
  sim_target = cosine(output, singerA centroid from 40 real singerA singing clips)   higher = more singerA
  sim_input  = cosine(output, its own input clip)                                     lower  = less leakage
  gain       = sim_target(output) - sim_target(input clip)                            how far it moved
  wer        = Whisper words of output vs of input                                    clarity cost
Writes outputs/exp_strength/<label>/<clip>.wav, results.csv, summary.json, and copies a real singerA clip.
"""
import csv, glob, json, os, re, shutil, subprocess, sys, time
from collections import OrderedDict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RVC = ROOT / "RVC"
OUT = ROOT / "outputs" / "exp_strength"
OUT.mkdir(parents=True, exist_ok=True)
env = dict(os.environ, PYTHONPATH=str(RVC), PYTHONSAFEPATH="1", PYTHONIOENCODING="utf-8",
           PATH=str(RVC) + os.pathsep + os.environ.get("PATH", ""))

import torch
# --- control model: pretrained base, saved in the same small-model format RVC writes after training
base = RVC / "assets" / "weights" / "BASE_pretrained_v2_40k.pth"
if not base.exists():
    ck = torch.load(RVC / "assets" / "pretrained_v2" / "f0G40k.pth", map_location="cpu")
    ck = ck.get("model", ck)
    cfg = json.load(open(RVC / "logs" / "singerA" / "config.json"))
    d, m = cfg["data"], cfg["model"]
    opt = OrderedDict()
    opt["weight"] = {k: v.half() for k, v in ck.items() if "enc_q" not in k}
    opt["config"] = [d["filter_length"] // 2 + 1, 32, m["inter_channels"], m["hidden_channels"], m["filter_channels"],
                     m["n_heads"], m["n_layers"], m["kernel_size"], m["p_dropout"], m["resblock"], m["resblock_kernel_sizes"],
                     m["resblock_dilation_sizes"], m["upsample_rates"], m["upsample_initial_channel"], m["upsample_kernel_sizes"],
                     m["spk_embed_dim"], m["gin_channels"], d["sampling_rate"]]
    opt["info"] = "pretrained base, no fine-tuning"; opt["sr"] = "40k"; opt["f0"] = 1; opt["version"] = "v2"
    torch.save(opt, base)
    print("wrote control model", base)

def weight(name, epoch):
    hits = sorted(glob.glob(str(RVC / "assets" / "weights" / f"{name}_e{epoch}_s*.pth")))
    return Path(hits[-1]).name if hits else None
def index(name):
    hits = sorted(glob.glob(str(RVC / "assets" / "indices" / f"added_*_{name}_v2*.index"))) or \
           sorted(glob.glob(str(RVC / "logs" / name / f"added_*_{name}_v2*.index")))
    return hits[-1] if hits else None

models = [("30min", weight("singerA", 40), index("singerA")),
          ("10min_sing", weight("singerA10", 120), index("singerA10")),
          ("10min_speech", weight("singerAsp10", 80), index("singerAsp10"))]
settings = [(0.0, 0.33), (0.5, 0.33), (0.75, 0.33), (1.0, 0.33), (0.75, 0.5), (1.0, 0.5)]
runs = []
for tag, w, ix in models:
    if not w: print("missing model", tag); continue
    for ir, pr in settings:
        runs.append((f"{tag}_idx{ir:g}_prot{pr:g}", w, ix if ir > 0 else None, ir, pr))
runs.append(("BASE_noFT_idx0", base.name, None, 0.0, 0.33))
runs.append(("BASE_noFT_singerAindex1", base.name, index("singerA"), 1.0, 0.33))   # index alone, no fine-tuning

clips = [("alto2.wav", 0), ("tenor1.wav", 12)]
conv_t = {}
for label, w, ix, ir, pr in runs:
    d = OUT / label; d.mkdir(exist_ok=True)
    for clip, pitch in clips:
        if (d / clip).exists(): continue
        cmd = [sys.executable, "infer/cli.py", "--model", w, "--input", str(ROOT / "test_inputs" / clip), "--output", str(d / clip),
               "--pitch", str(pitch), "--f0-method", "rmvpe", "--index-rate", str(ir), "--protect", str(pr), "--overwrite"]
        if ix: cmd += ["--index", ix]
        t = time.time(); r = subprocess.run(cmd, cwd=RVC, env=env)
        conv_t[(label, clip)] = round(time.time() - t, 1)
        if r.returncode: print("FAILED", label, clip)

# --- scoring
import librosa
from resemblyzer import VoiceEncoder, preprocess_wav
enc = VoiceEncoder(device="cuda" if torch.cuda.is_available() else "cpu")
emb = lambda p: enc.embed_utterance(preprocess_wav(str(p)))
cos = lambda a, b: float(np.dot(a, b) / np.linalg.norm(a) / np.linalg.norm(b))
tgt = sorted((ROOT / "datasets" / "target_voice" / "singerA").glob("*.wav"))
rng = np.random.default_rng(0)
tgt = [tgt[i] for i in rng.choice(len(tgt), size=min(40, len(tgt)), replace=False)]
centroid = np.mean([emb(p) for p in tgt], axis=0)
shutil.copy(tgt[0], OUT / "REAL_singerA_singing_example.wav")
inp = {c: emb(ROOT / "test_inputs" / c) for c, _ in clips}
base_sim = {c: cos(inp[c], centroid) for c, _ in clips}

from transformers import pipeline
asr = pipeline("automatic-speech-recognition", model="openai/whisper-small", device=0 if torch.cuda.is_available() else -1)
def words(p):
    y, _ = librosa.load(str(p), sr=16000, mono=True)
    t = asr({"raw": y, "sampling_rate": 16000}, generate_kwargs={"language": "english", "task": "transcribe"})["text"]
    return re.sub(r"[^a-z0-9' ]+", " ", t.lower()).split()
def wer(r, h):
    d = list(range(len(h) + 1))
    for i, a in enumerate(r, 1):
        prev, d[0] = d[0], i
        for j, b in enumerate(h, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (a != b))
    return d[-1] / max(len(r), 1)
ref_words = {c: words(ROOT / "test_inputs" / c) for c, _ in clips}

rows = []
for c, _ in clips:
    rows.append({"label": "INPUT (no conversion)", "clip": c, "sim_target": round(base_sim[c], 4), "sim_input": 1.0, "gain": 0.0, "wer": 0.0, "convert_sec": None})
for label, *_ in runs:
    for c, _ in clips:
        o = OUT / label / c
        if not o.exists(): continue
        e = emb(o)
        rows.append({"label": label, "clip": c, "sim_target": round(cos(e, centroid), 4), "sim_input": round(cos(e, inp[c]), 4),
                     "gain": round(cos(e, centroid) - base_sim[c], 4), "wer": round(wer(ref_words[c], words(o)), 3),
                     "convert_sec": conv_t.get((label, c))})
        print(rows[-1])
with open(OUT / "results.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
summary = {}
for r in rows:
    s = summary.setdefault(r["label"], {"sim_target": [], "sim_input": [], "gain": [], "wer": []})
    for k in s: s[k].append(r[k])
summary = {k: {m: round(float(np.mean(v)), 4) for m, v in s.items()} for k, s in summary.items()}
json.dump(summary, open(OUT / "summary.json", "w"), indent=2)
print("\nSUMMARY (mean of alto2 + tenor1)")
for k, s in summary.items(): print(f"{k:32s} {s}")
