# On-device (Android) plan for RVC v2 singing voice conversion

Goal: convert a dry vocal into the `singerA` voice **on an Android phone, offline**, first as
file-to-file conversion, later near-real-time.

## 1. What runs at inference time today (PyTorch, on the PC)

```
 input vocal (any sr)
   │ resample to 16 kHz
   ├──────────────► [A] HuBERT-base content encoder ─► 768-dim features @ 50 fps
   │                                                     │ (optional) [D] index retrieval: blend with
   │                                                     │     nearest training features (faiss)
   │                                                     │ upsample x2 → 100 fps
   └──────────────► [B] pitch extractor (RMVPE) ─► f0 @ 100 fps ─► shift by N semitones
                                                     │
                     [C] generator (VITS-style enc + NSF-HiFiGAN decoder, speaker 0)
                                                     │
                                                     ▼
                                           40 kHz output waveform
```

Measured sizes in this repo:

| Part | File | Size | Params | Notes |
|---|---|---|---|---|
| A HuBERT-base | `RVC/assets/hubert_base/pytorch_model.bin` | 181 MB (fp16) | ~95 M | transformer - same for every voice |
| B RMVPE | `RVC/assets/rmvpe/rmvpe.pt` | 173 MB | ~45 M | best quality, too heavy for phones |
| B' FCPE (alternative) | `torchfcpe/assets/fcpe_c_v001.pt` | 42 MB | ~10 M | already installed; built for real-time |
| C generator | `RVC/assets/weights/singerA_*.pth` | 55 MB (fp16) | 27.5 M | **the only per-voice part** |
| D index | `added_IVF*_singerA_v2.index` | ~100-200 MB | - | optional, can be dropped or shrunk |

Total today ≈ 410 MB → target on phone **≤ 150 MB** and **real-time factor < 1** (10 s of audio in < 10 s).

## Status (2026-11-22): PC side of phases 0-3 done, checkpoint `singerA_e40`

**How to reproduce** (Git Bash, repo root; `pip install -r requirements-ondevice.txt` once):
```bash
source scripts/env.sh                                   # same env vars as the .bat launchers
$PY scripts/export_onnx.py --model singerA_e40_s6080.pth   # -> exports/fp32 (+ checks vs PyTorch)
$PY scripts/quantize_onnx.py                            # -> exports/w16, exports/int8
$PY scripts/onnx_infer.py --models exports/int8 --input test_inputs --output outputs/onnx_int8 --auto-pitch
$PY scripts/eval_compare.py outputs/ref_fcpe_noidx outputs/onnx_int8 --floor outputs/ref_fcpe_noidx_run2
```
For a new checkpoint only the generator changes: `export_onnx.py --model <new>.pth --skip-shared`, then `quantize_onnx.py`.

**Export accuracy** (ONNX Runtime vs PyTorch, same inputs, at 3 different lengths each):
| Graph | worst relative difference |
|---|---|
| hubert_base | 1.6e-5 |
| fcpe (mel front-end rebuilt as conv1d, no STFT op) | 1.0e-6 |
| singerA_gen (noise disabled for the check) | 3.3e-5 |

Two export fixes were needed in the generator's relative-position attention: `_get_relative_embeddings`
(Python `max()`/`if`) and `_relative_position_to_absolute_position` / `_absolute_position_to_relative_position`
(`int(length)`) froze the traced length. `export_onnx.py` swaps in tensor-only versions during export.

**Quality on 4 unseen test clips** (`eval_compare.py`, vs PyTorch RVC with FCPE, no index):
| Variant | Size | mel_l1 | f0 RMS (cents) | voiced/unvoiced agree |
|---|---|---|---|---|
| *noise floor: PyTorch run 2* | - | *0.503* | *6.3* | *99.3 %* |
| ONNX fp32 | 511 MB | 0.506 | 9.8 | 99.2 % |
| ONNX w16 (fp16-stored weights) | 256 MB | 0.506 | 9.8 | 99.2 % |
| **ONNX int8** (HuBERT int8 MatMul, rest fp16-stored) | **175 MB** | 0.512 | 8.2 | 99.2 % |
| PyTorch with RMVPE instead of FCPE | - | 0.526 | 11.2 | 98.9 % |

All ONNX variants are inside the run-to-run noise of PyTorch itself. FCPE vs RMVPE differs only slightly more.

**Speed on this laptop's CPU** (8 threads, plugged-in state unknown after a crash; PyTorch measured at the same time
for the same clip: 21.2 s vs ONNX 18.0 s): RTF ≈ 2 (20 s for 10 s of audio). The **generator is ~80 % of the time**
(Conv layers of NSF-HiFiGAN), HuBERT ~13 %, FCPE ~4 %. So phone speed work should target the generator first
(fp16 compute on ARM, 32k model, smaller `upsample_initial_channel`).

**Not testable on PC:** `exports/int8/singerA_gen_fp16compute.onnx` (true fp16 maths) - x86 ONNX Runtime has
no fast fp16 kernels; it is meant for ARM phones (XNNPACK / NNAPI). `ConvInteger` (int8 convs) is also not
available in ORT CPU, so convs stay float.

**Phase 4 (Android app): built** - `android/` (see [android/README.md](../android/README.md)). The Kotlin pipeline
(`android/core`) is a port of `scripts/onnx_infer.py`; run on the PC through `android/cli` it scores mel_l1 0.507 vs
the PyTorch reference (noise floor 0.503), i.e. identical within RVC's randomness. Phone benchmarks below.

**Phone benchmark (2026-11-22)** - OnePlus CPH2691, Snapdragon 8 Gen 3 (SM8650), 8 cores, 12 GB, Android 16.
`exports/int8` models, 4 test clips (36 s of audio), 2nd (warm) run, app benchmark mode:

| Threads | XNNPACK | RTF | per 10 s clip: HuBERT / FCPE / generator |
|---|---|---|---|
| 4 | no | 1.75 | 1.3 s / 0.4 s / 15 s |
| 4 | yes | 1.70 | 1.3 s / 0.5 s / 15 s |
| 8 | no | 1.25 | 1.3 s / 0.5 s / 11 s |
| **8** | **yes** | **1.23** | 1.2 s / 0.4 s / 10.6 s |

Model load 1.3-2.1 s. Quality of the phone outputs vs the PyTorch reference: mel_l1 **0.510** (noise floor 0.503) -
same as the PC. RTF 1.23 = a 3-minute song takes ~3.7 min. **The generator is ~85 % of the time**, so speed
work targets it: (1) `singerA_gen_fp16compute.onnx` (fp16 maths on ARM), (2) NNAPI / QNN on the Hexagon NPU,
(3) a 32k model or smaller `upsample_initial_channel` (needs re-training), (4) skip silent chunks.

**Next:** generator speed (above) to get RTF < 1; re-export with the final checkpoint.

## 2. Plan in phases

### Phase 0 - Baseline and reference (PC, 0.5 day)
- Pick the final checkpoint (compare e100 / e150 / e200 by ear).
- Build a fixed **test set** in `test_inputs/` (5-10 clips, male + female, unseen singers).
- Render **reference outputs** with the PyTorch pipeline (`convert_song.bat`). Every later step is
  compared to these: mel-spectrogram L1 distance, F0 error (cents), and listening.
- Script: `scripts/eval_compare.py` (to write) → prints metrics for `outputs/ref/*` vs `outputs/<variant>/*`.

### Phase 1 - Swap RMVPE → FCPE (PC, 0.5 day)
- Convert the test set with `f0_method=fcpe` and compare to RMVPE. `infer/vc/pipeline.py` and the web UI
  (*Model Inference* tab) support fcpe; `infer/cli.py` only offers pm/rmvpe, so add `fcpe` to its `--f0-method` choices.
- FCPE is ~4x smaller and much faster; quality is usually close for clean dry vocals.
- If F0 quality is clearly worse: keep RMVPE but plan int8 for it, or try CREPE-tiny.

### Phase 2 - Export to ONNX (PC, 2-3 days)
Write `scripts/export_onnx.py` producing three graphs in `exports/`:

| Graph | Inputs | Outputs | Notes |
|---|---|---|---|
| `hubert_base.onnx` | `wav16k [1, T]` | `feats [1, T/320, 768]` | output of layer 12 (v2 uses final layer, no projection); dynamic T |
| `fcpe.onnx` | `wav16k [1, T]` (or mel) | `f0 [1, frames]` | do mel on device or inside graph; dynamic T |
| `singerA_gen.onnx` | `feats [1,F,768]`, `p_len`, `pitch [1,F]` (coarse int), `pitchf [1,F]`, `sid [1]`, `rnd [1,192,F]` | `audio [1,1,F*400]` | wrap `SynthesizerTrnMs768NSFsid.infer`; pass noise `rnd` as an input so ONNX stays deterministic |

- Opset 17, `dynamic_axes` on time; remove `weight_norm` before export.
- Verify with ONNX Runtime **on the PC** against PyTorch outputs (Phase 0 metrics) before touching Android.
- Index (D): first ship **without** it (`index_rate=0`). If timbre suffers, export a small k-means
  codebook (e.g. 4-10k vectors x 768, fp16 ≈ 8-15 MB) and do brute-force top-k on device.

### Phase 3 - Make it small and fast (PC, 2-3 days)
| Graph | Try first | Expected size | Watch out for |
|---|---|---|---|
| HuBERT | dynamic int8 quantisation (MatMul/Linear) | ~95 MB | transformers quantise well; check feature cosine sim > 0.98 |
| FCPE | fp16, then int8 | 10-20 MB | F0 error in cents |
| Generator | **fp16** | ~55 MB | int8 on NSF-HiFiGAN convs often adds buzz - test static int8 with calibration only if needed |

Further options if still too slow on the phone:
- Train the voice at **32k** instead of 40k (smaller upsampling stack, fewer samples to generate).
- Replace HuBERT-base with a distilled content encoder (e.g. DistilHuBERT-style, ~24 M params).
- Smaller generator config (`upsample_initial_channel 512 → 256`) - needs re-training the voice.

### Phase 4 - Android app, offline file conversion (1-2 weeks)
- **Runtime:** ONNX Runtime Android (`com.microsoft.onnxruntime:onnxruntime-android`),
  XNNPACK execution provider on CPU first; try NNAPI / QNN (Snapdragon) later.
- **Pipeline (Kotlin + a little C++ or pure Kotlin):**
  1. decode audio (MediaCodec) → mono float32 → resample to 16 kHz;
  2. cut into ~10 s chunks with ~0.5 s overlap, split at silences if possible;
  3. HuBERT → feats; FCPE → f0; shift f0 by semitones; f0 → coarse pitch (same mel formula as RVC);
  4. repeat feats x2 in time; run generator;
  5. cross-fade chunk overlaps; write 40 kHz WAV.
- Port the small numeric helpers exactly from `RVC/infer/vc/pipeline.py`
  (f0 → coarse bins, padding/trim lengths, rms mix) and unit-test them against Python outputs.
- UI: pick file, pick voice, pitch slider, convert, play.

### Phase 5 - Benchmark and iterate (ongoing)
Record per phone (low-end, mid, flagship): load time, peak RAM, RTF per graph, battery/thermal on a 3-min song.
Targets: RTF < 1 on a mid-range phone (Snapdragon 7-series), peak RAM < 1 GB.

### Phase 6 - Near-real-time (later)
- Streaming with 0.25-0.5 s blocks + context frames + SOLA cross-fade, as `RVC/infer/rtrvc.py` and
  `RVC/realtime_gui.py` do on PC. Needs RTF well below 1 (≈0.3-0.5) to leave headroom.
- Expect ~150-300 ms latency on a phone.

## 3. Deliverables in this repo
| Path | What |
|---|---|
| `scripts/eval_compare.py` | quality metrics between two folders of outputs |
| `scripts/export_onnx.py` | PyTorch → 3 ONNX graphs |
| `scripts/quantize_onnx.py` | fp16 / int8 variants |
| `scripts/onnx_infer.py` | full pipeline using only ONNX Runtime + numpy (reference for the Android port) |
| `exports/` | `.onnx` files (git-ignored; publish as a GitHub Release) |
| `android/` | Android Studio project (Phase 4) |

## 4. Risks
- **Quality loss from quantisation** - mitigated by fp16 generator and measuring every step.
- **FCPE vs RMVPE F0 quality** on breathy / falsetto passages (GTSinger has a lot of these).
- **Phone speed** - HuBERT is the biggest cost; distillation may be needed for low-end devices.
- **Licence** - GTSinger-based voices are non-commercial; ship commercially only with consented voices.
