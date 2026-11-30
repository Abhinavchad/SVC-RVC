"""Make the on-device copy of one voice generator in exports/int8, in the SAME format the phone's singerA uses:
fp16-stored weights + Cast to fp32 (the exports/w16 variant; full fp16 compute is only an experiment)."""
import shutil, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from quantize_onnx import weights_fp16_storage
v = sys.argv[1]; src = Path("exports/fp32")
for d in (Path("exports/w16"), Path("exports/int8")):
    weights_fp16_storage(src / f"{v}_gen.onnx", d / f"{v}_gen.onnx"); shutil.copy(src / f"{v}_gen.json", d / f"{v}_gen.json")
    print("wrote", d / f"{v}_gen.onnx", round((d / f"{v}_gen.onnx").stat().st_size / 2**20, 1), "MB")
