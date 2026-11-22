"""Sanity-check the install. Run via run_check.bat."""
import sys
from pathlib import Path
RVC = Path(__file__).resolve().parent.parent / "RVC"
ok = True
def need(path):
    global ok
    p = RVC / path
    good = p.exists()
    ok &= good
    print(("OK      " if good else "MISSING ") + str(path))

import torch
print("python", sys.version.split()[0], "| torch", torch.__version__, "| cuda", torch.version.cuda)
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    print(f"GPU: {props.name}, {props.total_memory/2**30:.1f} GB VRAM")
else:
    print("GPU: NOT AVAILABLE  <-- training will not work"); ok = False
for m in ("faiss", "librosa", "soundfile", "torchfcpe", "onnxruntime", "gradio"):
    try:
        __import__(m); print("OK      import", m)
    except Exception as e:
        ok = False; print("FAILED  import", m, "->", e)
for f in ("assets/hubert_base/pytorch_model.bin", "assets/hubert_base/config.json",
          "assets/rmvpe/rmvpe.pt", "assets/pretrained_v2/f0G40k.pth", "assets/pretrained_v2/f0D40k.pth",
          "assets/pretrained_v2/f0G48k.pth", "assets/pretrained_v2/f0D48k.pth",
          "ffmpeg.exe", "ffprobe.exe", "logs/mute"):
    need(f)
print("\nALL GOOD" if ok else "\nSOMETHING IS MISSING - see lines above")
