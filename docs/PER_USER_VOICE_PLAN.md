# Plan: a personal voice for every user ("Case 2")

**Goal:** each user records a short sample of their own voice, gets their own RVC voice model, and then converts
any singing into *their* voice **offline on the phone**, with the app we already have.

## Where we are (2026-11-22)
- One target voice (`singerA`, from 30 min of GTSinger EN-Alto-1) trained to epoch 40 (training paused; resumable).
- On-device conversion works: Android app + ONNX Runtime, RTF 1.23 on a Snapdragon 8 Gen 3, quality identical
  to PyTorch RVC (see [ON_DEVICE_PLAN.md](ON_DEVICE_PLAN.md)).
- Key fact: **only the target voice needs training.** Any *input* singer works without data (tested with an
  unseen male tenor and an unseen female alto). So Case 2 = training one small model **per user**.

## Architecture
```
PHONE                                   SERVER (GPU)                         PHONE
1. Consent + guided recording  ──►  3. Clean & check data          ──►  6. Download <user>_gen.onnx (~53 MB)
   (5-10 min, ~20 prompts)          4. Fine-tune RVC from base         7. Convert offline, as today
2. On-device quality checks         5. Export generator → ONNX,
   (noise, clipping, length)            quantise, quick quality test
```
Only the **generator** is per user. `hubert_base.onnx` + `fcpe.onnx` (~120 MB) are downloaded once and shared;
the app already finds voices by file name (`<voice>_gen.onnx`), so conversion needs almost no change.

## Components
### 1. Recording screen (app)
- Short guided prompts: scales, a few easy song lines, sustained vowels, some plain speech.
- Live level meter; reject takes that are too noisy, clipped, too quiet or too short **on the phone, before upload**.
- The quality of these minutes matters more than anything else downstream.

### 2. Training job (server)
- The same steps the web UI ran for singerA (`RVC/train/preprocess.py` → `extract_f0` → `extract_hubert_feature`
  → `train.py`), run headless in a container on a cloud GPU instead of through the web UI.
- Fine-tune from the pretrained base (`f0G40k.pth` / `f0D40k.pth`).
- Expected (to be measured): 5-10 min of audio ≈ 15-30 min on an RTX 4090 / A10-class GPU ≈ a few cents to
  ~1 USD per user.

### 3. Automatic checkpoint choice
- For singerA we compared checkpoints by ear; a server can't. Convert a fixed test clip with every saved
  checkpoint and score it automatically: `scripts/eval_compare.py`-style metrics + a speaker-similarity score
  (embedding distance to the user's own recordings). Pick the best, not the last (small data overfits).

### 4. Delivery
- `scripts/export_onnx.py --model <user>.pth --name <user> --skip-shared` + `scripts/quantize_onnx.py`
  → `<user>_gen.onnx` (~53 MB) + `<user>_gen.json` → app downloads into its `models/` folder.

### 5. Privacy & consent
- Clone only the account owner's own voice (consent step + voice check that the recording matches the account).
- Delete raw recordings after training (or keep only with explicit opt-in); keep a consent record.
- Training data with a licence that allows the product's use (GTSinger is non-commercial only).

## Open questions → cheap experiments first (all runnable on the 4 GB laptop)
| # | Question | Experiment | Decides |
|---|---|---|---|
| 1 | **How little data is enough?** | Train singerA on **2, 5, 10, 30 min** subsets; convert the same 4 test clips; compare by ear + `eval_compare.py` | recording length |
| 2 | **Can users just talk?** | GTSinger has **paired speech** from the same singer (`Paired_Speech_Group`): train on speech only, test on singing | what the recording screen asks for |
| 3 | **How fast can training be?** | Fewest epochs that still sound good (per data size from #1) | server cost per user |
| 4 | **Does a better base help with tiny data?** | Stock base vs. a base pre-trained on several GTSinger singers | quality at 2-5 min |

Start with **#1 and #2** - they decide the recording screen, the most important product decision.

## Alternatives considered
| Option | Verdict |
|---|---|
| Short recording + cloud fine-tuning (above) | **Chosen.** Standard for RVC-style products; best quality per minute of data |
| Train on speech instead of singing | Part of the plan (experiment #2); weaker outside the speaking range and on singing techniques |
| Cheaper training: stronger multi-singer base + adapter/LoRA-style fine-tuning | Later optimisation: less data, less GPU time, smaller per-user files |
| Zero-shot models (reference clip, no training; e.g. Seed-VC-style) | Research track only: no training step, but usually lower quality and much heavier on a phone |
| Training on the phone | Not practical: hours of sustained compute, heat and battery |

## Decisions needed from the product side
- **Where training runs:** own cloud GPU (control) vs. a rented on-demand GPU service (simplest start).
- **Recording length:** quick 2-3 min (lower quality) vs. 5-10 min (better) - experiments #1/#2 put numbers on it.

## Next steps
1. Experiments #1 and #2 on the laptop (training must not run at the same time as anything heavy: 16 GB RAM).
2. Headless training script (`scripts/train_voice.py`) that runs the whole RVC training without the web UI.
3. Automatic checkpoint scoring.
4. Recording screen in the app + upload/download, then the server job.
