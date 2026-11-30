r"""Headless RVC v2 fine-tuning (same steps and settings as the web UI's One-click training), with timing.

    run_py.bat scripts\train_voice.py --data datasets\target_voice\singerA_10min --name singerA10 --epochs 120

Stages (each timed): 1 slice/resample (train/preprocess.py) -> 2 F0 with RMVPE on GPU (extract_f0.py)
-> 3 HuBERT features (extract_hubert_feature.py) -> 4 filelist + config -> 5 fine-tune from the pretrained
v2 base (train/train.py) -> 6 feature index (train_index.py).
Settings default to the singerA run: 40k, f0 on, v2, batch 4, save every 10 epochs, latest ckpt only,
small model to assets/weights every save, pretrained f0G40k/f0D40k, preprocess_per 3.0 (4 GB GPU rule).
Writes logs/<name>/timing.json (stage seconds, per-epoch seconds, steps per epoch).
"""
import argparse, json, os, random, re, shutil, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RVC = ROOT / "RVC"
PY = sys.executable

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True, help="folder of cleaned dry vocals (prepare_dataset.py output)")
ap.add_argument("--name", required=True, help="experiment name (logs/<name>, weights <name>_e*.pth)")
ap.add_argument("--epochs", type=int, default=200)
ap.add_argument("--save-every", type=int, default=10)
ap.add_argument("--batch", type=int, default=4)
ap.add_argument("--workers", type=int, default=8)
ap.add_argument("--config-from", default="singerA", help="copy config.json from this experiment (identical model)")
ap.add_argument("--skip-to", choices=["preprocess", "f0", "feature", "train", "index"], default="preprocess")
a = ap.parse_args()

os.chdir(RVC)
env = dict(os.environ, PYTHONPATH=str(RVC), PYTHONSAFEPATH="1", PYTHONIOENCODING="utf-8",
           PATH=str(RVC) + os.pathsep + os.environ.get("PATH", ""))
exp = RVC / "logs" / a.name
exp.mkdir(parents=True, exist_ok=True)
data = (ROOT / a.data).resolve() if not Path(a.data).is_absolute() else Path(a.data)
timing = {"name": a.name, "data": str(data), "epochs": a.epochs, "batch": a.batch, "stages_sec": {}}
tfile = exp / "timing.json"
if tfile.exists():
    timing = {**json.load(open(tfile)), **{k: v for k, v in timing.items() if k != "stages_sec"}}
order = ["preprocess", "f0", "feature", "train", "index"]

def run(stage, args):
    if order.index(stage) < order.index(a.skip_to):
        print(f"[skip] {stage}"); return
    print(f"\n=== {stage}: {' '.join(args)}", flush=True)
    t = time.time()
    r = subprocess.run([PY] + args, env=env)
    timing["stages_sec"][stage] = round(time.time() - t, 1)
    json.dump(timing, open(tfile, "w"), indent=2)
    if r.returncode != 0:
        sys.exit(f"{stage} failed with exit code {r.returncode}")

# 1-3 feature pipeline (same commands the web UI builds)
run("preprocess", ["train/preprocess.py", str(data), "40000", str(a.workers), str(exp), "False", "3.0"])
run("f0", ["train/dataset/extract_f0.py", "cuda", "1", "0", "0", str(exp), "true"])
run("feature", ["train/dataset/extract_hubert_feature.py", "cuda:0", "1", "0", "0", str(exp), "v2", "true"])

# 4 filelist + config (replicates webui.run_train_model for single speaker, f0 on, v2)
if order.index(a.skip_to) <= order.index("train"):
    names = set(p.name.split(".")[0] for p in (exp / "0_gt_wavs").iterdir())
    for d in ["3_feature768", "2a_f0", "2b-f0nsf"]:
        names &= set(p.name.split(".")[0] for p in (exp / d).iterdir())
    if not names:
        sys.exit("no usable slices after feature extraction")
    e = lambda p: str(p).replace("\\", "\\\\")
    opt = [f"{e(exp/'0_gt_wavs')}/{n}.wav|{e(exp/'3_feature768')}/{n}.npy|{e(exp/'2a_f0')}/{n}.wav.npy|{e(exp/'2b-f0nsf')}/{n}.wav.npy|0"
           for n in sorted(names)]
    m = RVC / "logs" / "mute"
    opt += [f"{m}/0_gt_wavs/mute40k.wav|{m}/3_feature768/mute.npy|{m}/2a_f0/mute.wav.npy|{m}/2b-f0nsf/mute.wav.npy|0"] * 2
    random.shuffle(opt)
    (exp / "filelist.txt").write_text("\n".join(opt), encoding="utf8")
    cfg_src = RVC / "logs" / a.config_from / "config.json"
    shutil.copy(cfg_src if cfg_src.exists() else RVC / "configs" / "v1" / "40k.json", exp / "config.json")
    timing["n_slices"] = len(names)
    timing["steps_per_epoch"] = -(-len(opt) // a.batch)

# 5 fine-tune from the pretrained base
run("train", ["train/train.py", "-e", a.name, "-sr", "40k", "-f0", "1", "-bs", str(a.batch), "-g", "0",
              "-te", str(a.epochs), "-se", str(a.save_every), "-pg", "assets/pretrained_v2/f0G40k.pth",
              "-pd", "assets/pretrained_v2/f0D40k.pth", "-l", "1", "-c", "0", "-sw", "1", "-v", "v2"])
# 6 feature index
run("index", ["train/train_index.py", a.name, "v2", str(RVC / "assets" / "indices"), str(a.workers), "single"])

# per-epoch times from train.log
log = (exp / "train.log").read_text(encoding="utf8", errors="ignore")
ep = [int(h) * 3600 + int(mi) * 60 + float(s) for h, mi, s in re.findall(r"====> Epoch: \d+ \[[^\]]*\] \| \((\d+):(\d+):([\d.]+)\)", log)]
if ep:
    timing["epoch_sec_mean"] = round(sum(ep) / len(ep), 1)
    timing["epochs_logged"] = len(ep)
timing["total_min"] = round(sum(timing["stages_sec"].values()) / 60, 1)
json.dump(timing, open(tfile, "w"), indent=2)
print("\nTIMING", json.dumps(timing, indent=2))
