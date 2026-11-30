r"""Convert every wav in a folder with one RVC model (no scoring).
    run_py.bat scripts\convert_folder.py --model richa_e40_s1120.pth --index-rate 0 --src test_inputs_richa --dst outputs\exp_richa\custom_e40_idx0
Pitch: 0, or N semitones if the file name contains __pN (e.g. tenor1_falsetto__p12.wav). Existing outputs are skipped."""
import argparse, os, re, subprocess, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; RVC = ROOT / "RVC"
ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--index-rate", type=float, default=0)
ap.add_argument("--index", default=None); ap.add_argument("--src", required=True); ap.add_argument("--dst", required=True); a = ap.parse_args()
env = dict(os.environ, PYTHONPATH=str(RVC), PYTHONSAFEPATH="1", PYTHONIOENCODING="utf-8", PATH=str(RVC) + os.pathsep + os.environ.get("PATH", ""))
import glob
if "*" in a.model: a.model = Path(sorted(glob.glob(str(RVC / "assets" / "weights" / a.model)))[-1]).name
src, dst = ROOT / a.src, ROOT / a.dst; dst.mkdir(parents=True, exist_ok=True)
for f in sorted(src.glob("*.wav")):
    o = dst / f.name
    if o.exists(): continue
    m = re.search(r"__p(-?\d+)", f.stem); pitch = int(m.group(1)) if m else 0
    cmd = [sys.executable, "infer/cli.py", "--model", a.model, "--input", str(f), "--output", str(o), "--pitch", str(pitch),
           "--f0-method", "rmvpe", "--index-rate", str(a.index_rate), "--protect", "0.33", "--overwrite"]
    if a.index and a.index_rate > 0: cmd += ["--index", a.index]
    t = time.time(); r = subprocess.run(cmd, cwd=RVC, env=env)
    print(f"{f.name}: {'OK' if r.returncode == 0 else 'FAILED'} in {time.time()-t:.0f} s", flush=True)
