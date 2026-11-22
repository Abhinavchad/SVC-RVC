r"""Export the RVC v2 inference pipeline to three ONNX graphs for on-device use.

    hubert_base.onnx   wav16k [1, T] float32            -> feats [1, T//320, 768]
    fcpe.onnx          wav16k [1, T] float32            -> f0_hz [1, T//160 + 1]   (0 = unvoiced)
    <name>_gen.onnx    phone [1, F, 768], phone_lengths [1], pitch [1, F] int64,
                       pitchf [1, F], sid [1] int64, rnd [1, 192, F]  -> audio [1, 1, F * 400]

HuBERT and FCPE are the same for every voice; only the generator is per-voice.
Each graph is checked against PyTorch on CPU at several input lengths.

Run (from repo root, Git Bash):   source scripts/env.sh; $PY scripts/export_onnx.py --model singerA_e40_s6080.pth
Run (PowerShell):                 .\run_py.bat scripts\export_onnx.py --model singerA_e40_s6080.pth
"""
import argparse
import contextlib
import json
import os
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RVC = ROOT / "RVC"
sys.path.insert(0, str(RVC))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")  # export on CPU, never touch the training GPU
warnings.filterwarnings("ignore")

import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F

OPSET = 17


# ----------------------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------------------
def ort_session(path):
    so = ort.SessionOptions()
    so.log_severity_level = 3
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def report(name, ref, out):
    ref = np.asarray(ref, dtype=np.float64)
    out = np.asarray(out, dtype=np.float64)
    err = np.abs(ref - out)
    rel = err.max() / (np.abs(ref).max() + 1e-12)
    print(f"    {name:<28} shape {tuple(out.shape)}  max|diff| {err.max():.2e}  rel {rel:.2e}")
    return rel


def test_audio(n_samples, seed):
    """Deterministic 'singing-like' test signal: vibrato harmonics + a little noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_samples) / 16000.0
    f0 = 220 * 2 ** (rng.uniform(-6, 6) / 12) * (1 + 0.02 * np.sin(2 * np.pi * 5.5 * t))
    phase = 2 * np.pi * np.cumsum(f0) / 16000.0
    x = sum(0.3 / k * np.sin(k * phase) for k in range(1, 8))
    x[: n_samples // 6] *= 0.02  # a quiet (unvoiced-ish) start
    x += 0.01 * rng.standard_normal(n_samples)
    return (0.8 * x / np.abs(x).max()).astype(np.float32)


# ----------------------------------------------------------------------------------------------
# 1. HuBERT content encoder
# ----------------------------------------------------------------------------------------------
class HubertWrapper(torch.nn.Module):
    def __init__(self, hubert):
        super().__init__()
        self.hubert = hubert

    def forward(self, wav):  # [1, T]  (RVC v2 uses the last layer; no normalisation, see preprocessor_config)
        return self.hubert(input_values=wav, return_dict=True).last_hidden_state


def export_hubert(out_dir):
    from transformers import HubertModel

    path = out_dir / "hubert_base.onnx"
    model = HubertModel.from_pretrained(
        str(RVC / "assets" / "hubert_base"), local_files_only=True,
        torch_dtype=torch.float32, attn_implementation="eager",
    ).eval()
    w = HubertWrapper(model).eval()
    dummy = torch.from_numpy(test_audio(16000 * 3, 0))[None]
    print(f"[hubert] exporting -> {path.name}")
    with torch.no_grad():
        torch.onnx.export(
            w, (dummy,), str(path), opset_version=OPSET, do_constant_folding=True,
            input_names=["wav16k"], output_names=["feats"],
            dynamic_axes={"wav16k": {1: "samples"}, "feats": {1: "frames"}},
        )
    sess = ort_session(path)
    worst = 0
    for n, seed in ((16000 * 3, 1), (16000 * 7 + 123, 2), (16000 * 1 + 7, 3)):
        x = torch.from_numpy(test_audio(n, seed))[None]
        with torch.no_grad():
            ref = w(x).numpy()
        out = sess.run(None, {"wav16k": x.numpy()})[0]
        worst = max(worst, report(f"hubert T={n}", ref, out))
    return path, worst


# ----------------------------------------------------------------------------------------------
# 2. FCPE pitch estimator (mel front-end done with conv1d -> no STFT op needed on device)
# ----------------------------------------------------------------------------------------------
class FcpeWrapper(torch.nn.Module):
    """wav16k [1, T] -> f0 Hz [1, T//160 + 1], 0 where unvoiced.
    Bit-for-bit the same maths as torchfcpe (Wav2MelModule + local_argmax decoder, threshold 0.006),
    which is what RVC's pipeline calls for f0_method='fcpe'."""

    def __init__(self, infer_model, threshold=0.006):
        super().__init__()
        mel = infer_model.wav2mel.mel_extractor
        self.n_fft, self.win, self.hop = mel.n_fft, mel.win_size, mel.hop_length
        self.clip_val = mel.clip_val
        assert self.n_fft == self.win == 1024 and self.hop == 160
        window = torch.hann_window(self.win).double()          # torch.stft default: periodic Hann
        n = torch.arange(self.n_fft).double()
        k = torch.arange(self.n_fft // 2 + 1).double()
        ang = 2 * torch.pi * k[:, None] * n[None, :] / self.n_fft
        basis = torch.cat([torch.cos(ang) * window, -torch.sin(ang) * window], 0)  # [2*513, 1024]
        self.register_buffer("stft_basis", basis.float()[:, None, :])
        self.register_buffer("mel_basis", mel.mel_basis.float())               # [128, 513]
        self.model = infer_model.model
        self.register_buffer("cent_table", infer_model.model.cent_table.float())
        self.out_dims = int(infer_model.model.out_dims)
        self.threshold = threshold

    def forward(self, wav):  # [1, T]
        pad_l = (self.win - self.hop) // 2
        pad_r = (self.win - self.hop + 1) // 2
        y = F.pad(wav[:, None, :], (pad_l, pad_r), mode="reflect")
        spec = F.conv1d(y, self.stft_basis, stride=self.hop)                 # [1, 1026, frames]
        re, im = spec[:, : self.n_fft // 2 + 1], spec[:, self.n_fft // 2 + 1:]
        mag = torch.sqrt(re * re + im * im + 1e-9)
        mel = torch.log(torch.clamp(torch.matmul(self.mel_basis, mag), min=self.clip_val))
        mel = mel.transpose(1, 2)                                            # [1, frames, 128]
        mel = torch.cat([mel, mel[:, -1:, :]], 1)                             # torchfcpe: n_frames = T//160 + 1
        latent = self.model(mel)                                             # [1, N, 360]
        conf, idx = torch.max(latent, dim=-1, keepdim=True)
        local = torch.clamp(idx - 4 + torch.arange(9, device=wav.device), 0, self.out_dims - 1)
        ci = self.cent_table[local]                                          # [1, N, 9]
        yl = torch.gather(latent, -1, local)
        cents = torch.sum(ci * yl, -1) / torch.sum(yl, -1)                    # [1, N]
        f0 = 10.0 * torch.pow(2.0, cents / 1200.0)
        return torch.where(conf[..., 0] > self.threshold, f0, torch.zeros_like(f0))


def export_fcpe(out_dir):
    from torchfcpe import spawn_bundled_infer_model

    path = out_dir / "fcpe.onnx"
    infer = spawn_bundled_infer_model("cpu")
    w = FcpeWrapper(infer).eval()
    dummy = torch.from_numpy(test_audio(16000 * 3, 0))[None]
    print(f"[fcpe] exporting -> {path.name}")
    with torch.no_grad():
        torch.onnx.export(
            w, (dummy,), str(path), opset_version=OPSET, do_constant_folding=True,
            input_names=["wav16k"], output_names=["f0"],
            dynamic_axes={"wav16k": {1: "samples"}, "f0": {1: "frames"}},
        )
    sess = ort_session(path)
    worst = 0
    for n, seed in ((16000 * 3, 1), (16000 * 7 + 123, 2), (16000 * 1 + 7, 3)):
        x = torch.from_numpy(test_audio(n, seed))[None]
        with torch.no_grad():
            ref = infer.infer(x[..., None], sr=16000, decoder_mode="local_argmax", threshold=0.006)[0, :, 0].numpy()
            mine = w(x)[0].numpy()
        out = sess.run(None, {"wav16k": x.numpy()})[0][0]
        report(f"fcpe torch-vs-wrapper T={n}", ref, mine)
        worst = max(worst, report(f"fcpe torch-vs-onnx    T={n}", ref, out))
    return path, worst


# ----------------------------------------------------------------------------------------------
# 3. Generator (per voice)
# ----------------------------------------------------------------------------------------------
def _rel_embeddings_export(self, relative_embeddings, length):
    """Tensor-only version of MultiHeadAttention._get_relative_embeddings (valid for length > window_size,
    i.e. > 10 frames = 0.1 s, always true for our chunks). The original uses Python max()/if, which an
    ONNX trace would freeze to the example length."""
    pad = length - (self.window_size + 1)
    padded = F.pad(relative_embeddings, [0, 0, pad, pad, 0, 0])
    return padded[:, 0: 2 * length - 1]


def _rel_to_abs_export(self, x):
    """Same as MultiHeadAttention._relative_position_to_absolute_position without int() casts
    (int(length) freezes the traced length into the graph)."""
    batch, heads, length, _ = x.size()
    x = F.pad(x, [0, 1, 0, 0, 0, 0, 0, 0])
    x_flat = x.view([batch, heads, length * 2 * length])
    x_flat = F.pad(x_flat, [0, length - 1, 0, 0, 0, 0])
    return x_flat.view([batch, heads, length + 1, 2 * length - 1])[:, :, :length, length - 1:]


def _abs_to_rel_export(self, x):
    """Same as MultiHeadAttention._absolute_position_to_relative_position without int() casts."""
    batch, heads, length, _ = x.size()
    x = F.pad(x, [0, length - 1, 0, 0, 0, 0, 0, 0])
    x_flat = x.view([batch, heads, length * length + length * (length - 1)])
    x_flat = F.pad(x_flat, [length, 0, 0, 0, 0, 0])
    return x_flat.view([batch, heads, length, 2 * length])[:, :, :, 1:]


class GenWrapper(torch.nn.Module):
    """net_g.infer() with the prior noise passed in as `rnd` (keeps the graph simple and testable).
    The tiny excitation noise inside the NSF source module stays in the graph (RandomNormalLike)."""

    def __init__(self, net_g):
        super().__init__()
        self.net_g = net_g

    def forward(self, phone, phone_lengths, pitch, pitchf, sid, rnd):
        n = self.net_g
        g = n.emb_g(sid).unsqueeze(-1)
        m_p, logs_p, x_mask = n.enc_p(phone, pitch, phone_lengths)
        z_p = (m_p + torch.exp(logs_p) * rnd * 0.66666) * x_mask
        z = n.flow(z_p, x_mask, g=g, reverse=True)
        return n.dec(z * x_mask, pitchf, g=g)


@contextlib.contextmanager
def no_random_noise():
    """For strict PyTorch-vs-ONNX checks: make every random op return zeros."""
    rl, r = torch.randn_like, torch.rand
    torch.randn_like = lambda x, *a, **k: torch.zeros_like(x)
    torch.rand = lambda *a, **k: torch.zeros(*a, **{kk: v for kk, v in k.items() if kk in ("device", "dtype")})
    try:
        yield
    finally:
        torch.randn_like, torch.rand = rl, r


def load_generator(model_path):
    from infer.module import attentions
    from infer.module.models import SynthesizerTrnMs768NSFsid

    cpt = torch.load(str(model_path), map_location="cpu")
    if cpt.get("version", "v1") != "v2" or not cpt.get("f0", 1):
        raise SystemExit("only RVC v2 models with pitch guidance (f0=1) are supported")
    cfg = list(cpt["config"])
    cfg[-3] = cpt["weight"]["emb_g.weight"].shape[0]
    net_g = SynthesizerTrnMs768NSFsid(*cfg, is_half=False)
    del net_g.enc_q
    net_g.load_state_dict(cpt["weight"], strict=False)
    net_g = net_g.float().eval()
    net_g.remove_weight_norm()
    mha = attentions.MultiHeadAttention
    mha._get_relative_embeddings = _rel_embeddings_export
    mha._relative_position_to_absolute_position = _rel_to_abs_export
    mha._absolute_position_to_relative_position = _abs_to_rel_export
    return net_g, cpt


def gen_inputs(frames, seed):
    rng = np.random.default_rng(seed)
    phone = rng.standard_normal((1, frames, 768)).astype(np.float32)
    t = np.arange(frames) / 100.0
    pitchf = (300 * (1 + 0.03 * np.sin(2 * np.pi * 5 * t))).astype(np.float32)[None]
    pitchf[:, : frames // 8] = 0  # unvoiced head
    f0_mel = 1127 * np.log(1 + pitchf / 700)
    lo, hi = 1127 * np.log(1 + 50 / 700), 1127 * np.log(1 + 1100 / 700)
    pitch = np.where(f0_mel > 0, (f0_mel - lo) * 254 / (hi - lo) + 1, 1)
    pitch = np.clip(np.rint(pitch), 1, 255).astype(np.int64)
    return {
        "phone": phone, "phone_lengths": np.array([frames], np.int64), "pitch": pitch,
        "pitchf": pitchf, "sid": np.array([0], np.int64),
        "rnd": rng.standard_normal((1, 192, frames)).astype(np.float32),
    }


def export_generator(model_path, out_dir, name):
    net_g, cpt = load_generator(model_path)
    w = GenWrapper(net_g).eval()
    names = ["phone", "phone_lengths", "pitch", "pitchf", "sid", "rnd"]
    dyn = {"phone": {1: "frames"}, "pitch": {1: "frames"}, "pitchf": {1: "frames"},
           "rnd": {2: "frames"}, "audio": {2: "samples"}}

    def do_export(path):
        d = gen_inputs(200, 0)
        args = tuple(torch.from_numpy(d[k]) for k in names)
        with torch.no_grad():
            torch.onnx.export(w, args, str(path), opset_version=OPSET, do_constant_folding=True,
                              input_names=names, output_names=["audio"], dynamic_axes=dyn)

    # strict check: same graph, noise forced to zero in both PyTorch and ONNX
    tmp = out_dir / f"_{name}_gen_nonoise.onnx"
    print(f"[generator] strict check (noise disabled) ...")
    with no_random_noise():
        do_export(tmp)
        sess = ort_session(tmp)
        worst = 0
        for frames, seed in ((200, 1), (517, 2), (90, 3)):
            d = gen_inputs(frames, seed)
            with torch.no_grad():
                ref = w(*(torch.from_numpy(d[k]) for k in names)).numpy()
            out = sess.run(None, d)[0]
            worst = max(worst, report(f"generator F={frames}", ref, out))
    del sess
    tmp.unlink()

    path = out_dir / f"{name}_gen.onnx"
    print(f"[generator] exporting -> {path.name}")
    do_export(path)
    meta = {
        "name": name, "source_checkpoint": Path(model_path).name, "sample_rate": int(cpt["config"][-1]),
        "version": cpt.get("version"), "f0": int(cpt.get("f0", 1)), "hop_out": 400,
        "n_speakers": int(cpt["weight"]["emb_g.weight"].shape[0]), "inter_channels": 192,
    }
    (out_dir / f"{name}_gen.json").write_text(json.dumps(meta, indent=2))
    return path, worst


# ----------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="voice .pth (file in RVC/assets/weights or a path)")
    ap.add_argument("--name", help="voice name for the generator file (default: model name up to _e<epoch>)")
    ap.add_argument("--out", default=str(ROOT / "exports" / "fp32"))
    ap.add_argument("--skip-shared", action="store_true", help="only export the generator (HuBERT/FCPE exist)")
    a = ap.parse_args()

    model = Path(a.model)
    if not model.is_file():
        model = RVC / "assets" / "weights" / a.model
    name = a.name or model.stem.split("_e")[0]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)

    results = []
    if not a.skip_shared:
        results.append(export_hubert(out))
        results.append(export_fcpe(out))
    results.append(export_generator(model, out, name))

    print("\nExported:")
    ok = True
    for p, rel in results:
        good = rel < 1e-3
        ok &= good
        print(f"  {'OK  ' if good else 'WARN'} {p.name:<28} {p.stat().st_size / 2**20:7.1f} MB   worst rel. diff {rel:.1e}")
    print("All graphs match PyTorch." if ok else "Some graphs differ from PyTorch more than 1e-3 - check above.")


if __name__ == "__main__":
    main()
