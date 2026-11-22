"""Download the base models RVC v2 needs into RVC/assets (run inside the svc-rvc env)."""
import shutil, zipfile
from pathlib import Path
from huggingface_hub import hf_hub_download, snapshot_download

REPO = "lj1995/VoiceConversionWebUI"
RVC = Path(__file__).resolve().parent.parent / "RVC"
ASSETS = RVC / "assets"
ASSETS.mkdir(exist_ok=True)

print("[1/5] HuBERT (content encoder)")
snapshot_download(REPO, allow_patterns=["hubert_base/*"], local_dir=ASSETS)

print("[2/5] RMVPE (pitch extractor)")
hf_hub_download(REPO, "rmvpe.pt", local_dir=ASSETS / "rmvpe")

print("[3/5] v2 pretrained generator/discriminator (40k and 48k, with f0)")
snapshot_download(REPO, allow_patterns=[
    "pretrained_v2/f0G40k.pth", "pretrained_v2/f0D40k.pth",
    "pretrained_v2/f0G48k.pth", "pretrained_v2/f0D48k.pth"], local_dir=ASSETS)

print("[4/5] mute samples used during training")
z = hf_hub_download(REPO, "mute.zip", local_dir=RVC / ".model-downloads")
with zipfile.ZipFile(z) as f:
    f.extractall(RVC / "logs")

print("[5/5] ffmpeg / ffprobe for Windows")
for name in ("ffmpeg.exe", "ffprobe.exe"):
    p = hf_hub_download(REPO, name, local_dir=RVC / ".model-downloads")
    shutil.copy(p, RVC / name)

print("Done.")
