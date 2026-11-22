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
