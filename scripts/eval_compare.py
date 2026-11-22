r"""Compare two folders of converted audio (same file names), e.g. PyTorch reference vs ONNX output.

Metrics per file (both resampled to 40 kHz, aligned to the shorter length):
  mel_l1     mean |log-mel A - log-mel B| (80 mels). Lower = closer timbre/content. 0 = identical.
  f0_cents   RMS pitch difference in cents over frames voiced in both (Praat pitch). 100 cents = 1 semitone.
  vuv_agree  % of frames where both agree on voiced/unvoiced.
  len_diff   length difference in ms.

RVC's generator injects random noise, so two PyTorch runs of the same model never match exactly.
Compare against a second PyTorch run (--floor) to know the "same model" noise floor.

    $PY scripts/eval_compare.py outputs/ref_fcpe_noidx outputs/onnx_fp32 [--floor outputs/ref_fcpe_noidx_run2]
"""
import argparse
import sys
from pathlib import Path

import librosa
import numpy as np
import parselmouth

SR = 40000


def load(p):
    y, _ = librosa.load(str(p), sr=SR, mono=True)
    return y


def log_mel(y):
    m = librosa.feature.melspectrogram(y=y, sr=SR, n_fft=2048, hop_length=400, n_mels=80, fmin=40, fmax=12000)
    return np.log(np.maximum(m, 1e-5))


def f0(y):
    p = parselmouth.Sound(y, SR).to_pitch_ac(time_step=0.01, pitch_floor=60, pitch_ceiling=1200)
    return p.selected_array["frequency"]


def compare(a, b):
    ya, yb = load(a), load(b)
    n = min(len(ya), len(yb))
    ma, mb = log_mel(ya[:n]), log_mel(yb[:n])
    fa, fb = f0(ya[:n]), f0(yb[:n])
    k = min(len(fa), len(fb))
    fa, fb = fa[:k], fb[:k]
    both = (fa > 0) & (fb > 0)
    cents = 1200 * np.log2(fb[both] / fa[both]) if both.any() else np.array([np.nan])
    return {
        "mel_l1": float(np.mean(np.abs(ma - mb))),
        "f0_cents": float(np.sqrt(np.mean(cents ** 2))),
        "vuv_agree": float(100 * np.mean((fa > 0) == (fb > 0))),
        "len_diff": 1000 * (len(yb) - len(ya)) / SR,
    }


def table(ref, test, label):
    rows = []
    for fa in sorted(Path(ref).glob("*.wav")):
        fb = Path(test) / fa.name
        if fb.exists():
            rows.append((fa.stem, compare(fa, fb)))
    if not rows:
        sys.exit(f"no matching .wav names between {ref} and {test}")
    print(f"\n{label}:  {ref}  vs  {test}")
    print(f"  {'file':<18}{'mel_l1':>8}{'f0_cents':>10}{'vuv_agree%':>12}{'len_diff_ms':>13}")
    for name, r in rows:
        print(f"  {name:<18}{r['mel_l1']:>8.3f}{r['f0_cents']:>10.1f}{r['vuv_agree']:>12.1f}{r['len_diff']:>13.1f}")
    mean = {k: float(np.nanmean([r[k] for _, r in rows])) for k in rows[0][1]}
    print(f"  {'MEAN':<18}{mean['mel_l1']:>8.3f}{mean['f0_cents']:>10.1f}{mean['vuv_agree']:>12.1f}{mean['len_diff']:>13.1f}")
    return mean


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ref")
    ap.add_argument("test", nargs="+", help="one or more folders to compare against ref")
    ap.add_argument("--floor", help="second run of the reference pipeline (noise floor)")
    a = ap.parse_args()
    if a.floor:
        table(a.ref, a.floor, "NOISE FLOOR (same pipeline, different random noise)")
    for t in a.test:
        table(a.ref, t, "TEST")


if __name__ == "__main__":
    main()
