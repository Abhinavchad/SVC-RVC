r"""RVC v2 voice conversion using ONLY ONNX Runtime + numpy/scipy (no PyTorch).

This is the reference implementation for the Android port: every step here maps 1:1 to
RVC/infer/vc/pipeline.py (CPU settings: x_pad=1, x_query=6, x_center=38, x_max=41) so outputs can be
compared with the PyTorch pipeline.

    source scripts/env.sh
    $PY scripts/onnx_infer.py --models exports/fp32 --voice singerA --input test_inputs/tenor1.wav \
        --output outputs/onnx/tenor1.wav --pitch 12 [--index RVC/logs/singerA/added_*.index --index-rate 0.5]

    --input / --output may also be folders (then every .wav is converted; pitch +12 for names starting
    with "tenor" when --auto-pitch is given, as in our test set).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf
from scipy import signal

SR_IN = 16000          # HuBERT / FCPE rate
WINDOW = 160           # 10 ms frames for pitch and (after x2) features
X_PAD, X_QUERY, X_CENTER, X_MAX = 1, 6, 38, 41   # RVC CPU config (seconds)
F0_MIN, F0_MAX = 50.0, 1100.0
_BH, _AH = signal.butter(N=5, Wn=48, btype="high", fs=SR_IN)


def load_audio_16k(path):
    import librosa
    y, _ = librosa.load(str(path), sr=SR_IN, mono=True)
    peak = np.abs(y).max() / 0.95                  # same pre-normalisation as RVC's vc_single
    if peak > 1:
        y = y / peak
    return y.astype(np.float32)


class RvcOnnx:
    def __init__(self, model_dir, voice, threads=0, index_path=None, providers=None):
        model_dir = Path(model_dir)
        so = ort.SessionOptions()
        so.log_severity_level = 3
        if threads:
            so.intra_op_num_threads = threads
        prov = providers or ["CPUExecutionProvider"]

        def find(stem):
            for ext in (".onnx",):
                p = model_dir / f"{stem}{ext}"
                if p.exists():
                    return p
            raise FileNotFoundError(model_dir / f"{stem}.onnx")

        t = time.time()
        self.hubert = ort.InferenceSession(str(find("hubert_base")), so, providers=prov)
        self.fcpe = ort.InferenceSession(str(find("fcpe")), so, providers=prov)
        self.gen = ort.InferenceSession(str(find(f"{voice}_gen")), so, providers=prov)
        self.load_time = time.time() - t
        meta_path = model_dir / f"{voice}_gen.json"
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        self.tgt_sr = int(meta.get("sample_rate", 40000))
        self.gen_in = {i.name: i.type for i in self.gen.get_inputs()}
        self.index = self.index_vectors = None
        if index_path:
            import faiss  # PC only; on device a small k-means codebook replaces this (see ON_DEVICE_PLAN)
            self.index = faiss.read_index(str(index_path))
            self.index_vectors = self.index.reconstruct_n(0, self.index.ntotal)
        self.times = {"hubert": 0.0, "fcpe": 0.0, "gen": 0.0}

    # ---- pitch --------------------------------------------------------------------------------
    def get_f0(self, x, f0_up_key):
        t = time.time()
        f0 = self.fcpe.run(None, {"wav16k": x[None].astype(np.float32)})[0][0].astype(np.float64)
        self.times["fcpe"] += time.time() - t
        uv = f0 == 0
        if uv.any() and (~uv).any():
            f0[uv] = np.interp(np.where(uv)[0], np.where(~uv)[0], f0[~uv])
        f0 *= 2 ** (f0_up_key / 12)
        f0bak = f0.copy()
        mel_min, mel_max = 1127 * np.log(1 + F0_MIN / 700), 1127 * np.log(1 + F0_MAX / 700)
        f0_mel = 1127 * np.log(1 + f0 / 700)
        pos = f0_mel > 0
        f0_mel[pos] = (f0_mel[pos] - mel_min) * 254 / (mel_max - mel_min) + 1
        f0_mel[f0_mel <= 1] = 1
        f0_mel[f0_mel > 255] = 255
        return np.rint(f0_mel).astype(np.int64), f0bak.astype(np.float32)

    # ---- one chunk ----------------------------------------------------------------------------
    def vc(self, audio0, pitch, pitchf, index_rate, protect, rng):
        t = time.time()
        feats = self.hubert.run(None, {"wav16k": audio0[None].astype(np.float32)})[0]   # [1, F, 768]
        self.times["hubert"] += time.time() - t
        feats0 = feats.copy()
        if self.index is not None and index_rate != 0:
            score, ix = self.index.search(feats[0].astype(np.float32), k=8)
            weight = np.square(1 / score)
            weight /= weight.sum(axis=1, keepdims=True)
            npy = np.sum(self.index_vectors[ix] * weight[..., None], axis=1)
            feats = npy[None].astype(np.float32) * index_rate + (1 - index_rate) * feats
        feats = np.repeat(feats, 2, axis=1)            # F.interpolate(scale_factor=2), nearest
        feats0 = np.repeat(feats0, 2, axis=1)
        p_len = audio0.shape[0] // WINDOW
        if feats.shape[1] < p_len:
            p_len = feats.shape[1]
        pitch, pitchf = pitch[:p_len], pitchf[:p_len]
        feats, feats0 = feats[:, :p_len], feats0[:, :p_len]
        if protect < 0.5:
            pff = np.where(pitchf > 0, 1.0, protect).astype(np.float32)
            pff[pitchf < 1] = protect
            feats = feats * pff[None, :, None] + feats0 * (1 - pff[None, :, None])
        feed = {
            "phone": feats.astype(np.float32),
            "phone_lengths": np.array([p_len], np.int64),
            "pitch": pitch[None].astype(np.int64),
            "pitchf": pitchf[None].astype(np.float32),
            "sid": np.array([0], np.int64),
            "rnd": rng.standard_normal((1, 192, p_len)).astype(np.float32),
        }
        if "float16" in self.gen_in.get("phone", ""):
            for k in ("phone", "pitchf", "rnd"):
                feed[k] = feed[k].astype(np.float16)
        t = time.time()
        out = self.gen.run(None, feed)[0]
        self.times["gen"] += time.time() - t
        return out[0, 0].astype(np.float32)

    # ---- full file (same chunking as RVC Pipeline.pipeline) --------------------------------------
    def convert(self, audio, f0_up_key=0, index_rate=0.0, protect=0.33, seed=0):
        rng = np.random.default_rng(seed)
        t_pad, t_pad_tgt = SR_IN * X_PAD, self.tgt_sr * X_PAD
        t_pad2, t_query, t_center, t_max = t_pad * 2, SR_IN * X_QUERY, SR_IN * X_CENTER, SR_IN * X_MAX

        audio = signal.filtfilt(_BH, _AH, audio)
        audio_pad = np.pad(audio, (WINDOW // 2, WINDOW // 2), mode="reflect")
        opt_ts = []
        if audio_pad.shape[0] > t_max:          # split long audio at the quietest point near every 38 s
            audio_sum = np.zeros_like(audio)
            for i in range(WINDOW):
                audio_sum += np.abs(audio_pad[i: i - WINDOW])
            for t in range(t_center, audio.shape[0], t_center):
                seg = audio_sum[t - t_query: t + t_query]
                opt_ts.append(t - t_query + int(np.where(seg == seg.min())[0][0]))

        audio_pad = np.pad(audio, (t_pad, t_pad), mode="reflect")
        p_len = audio_pad.shape[0] // WINDOW
        pitch, pitchf = self.get_f0(audio_pad, f0_up_key)
        pitch, pitchf = pitch[:p_len], pitchf[:p_len]

        out, s, t = [], 0, None
        for t in opt_ts:
            t = t // WINDOW * WINDOW
            out.append(self.vc(audio_pad[s: t + t_pad2 + WINDOW],
                               pitch[s // WINDOW: (t + t_pad2) // WINDOW],
                               pitchf[s // WINDOW: (t + t_pad2) // WINDOW],
                               index_rate, protect, rng)[t_pad_tgt:-t_pad_tgt])
            s = t
        start = 0 if t is None else t
        out.append(self.vc(audio_pad[start:], pitch[start // WINDOW:], pitchf[start // WINDOW:],
                           index_rate, protect, rng)[t_pad_tgt:-t_pad_tgt])
        y = np.concatenate(out)
        peak = np.abs(y).max() / 0.99
        scale = 32768 / peak if peak > 1 else 32768
        return np.clip(y * scale, -32768, 32767).astype(np.int16)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default="exports/fp32", help="folder with hubert_base / fcpe / <voice>_gen .onnx")
    ap.add_argument("--voice", default="singerA")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--pitch", type=int, default=0)
    ap.add_argument("--auto-pitch", action="store_true", help="folder mode: +12 for files starting with 'tenor'")
    ap.add_argument("--index", help="faiss .index for feature retrieval (PC only)")
    ap.add_argument("--index-rate", type=float, default=0.0)
    ap.add_argument("--protect", type=float, default=0.33)
    ap.add_argument("--threads", type=int, default=0, help="ONNX Runtime intra-op threads (0 = all cores)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    rvc = RvcOnnx(a.models, a.voice, a.threads, a.index if a.index_rate else None)
    print(f"loaded models in {rvc.load_time:.1f}s from {a.models}")
    src, dst = Path(a.input), Path(a.output)
    jobs = [(f, dst / f.name) for f in sorted(src.glob("*.wav"))] if src.is_dir() else [(src, dst)]
    total_audio = total_time = 0.0
    for inp, outp in jobs:
        pitch = (12 if inp.stem.startswith("tenor") else 0) if a.auto_pitch else a.pitch
        x = load_audio_16k(inp)
        t = time.time()
        y = rvc.convert(x, pitch, a.index_rate, a.protect, a.seed)
        dt = time.time() - t
        outp.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(outp), y, rvc.tgt_sr, subtype="PCM_16")
        dur = len(x) / SR_IN
        total_audio += dur
        total_time += dt
        print(f"{inp.name}: {dur:.1f}s audio in {dt:.2f}s (RTF {dt / dur:.2f}) -> {outp}")
    tt = rvc.times
    print(f"total RTF {total_time / total_audio:.2f} | hubert {tt['hubert']:.1f}s  fcpe {tt['fcpe']:.1f}s  "
          f"generator {tt['gen']:.1f}s")


if __name__ == "__main__":
    main()
