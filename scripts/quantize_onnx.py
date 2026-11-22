r"""Make smaller ONNX variants of the exported graphs for on-device use.

    source scripts/env.sh
    $PY scripts/quantize_onnx.py --src exports/fp32 --voice singerA

Writes (inputs/outputs always stay float32, so app code is the same for every variant):
    exports/int8/   hubert_base.onnx  dynamic int8 MatMul/Gemm + fp16 storage for the remaining (conv) weights
                    fcpe.onnx         same (ORT CPU has no ConvInteger kernel for int8 weights, so convs stay float)
                    <voice>_gen.onnx  fp16 weights + fp16 compute                   <- NSF-HiFiGAN, int8 adds buzz
    exports/w16/    same as fp32 but every weight stored as fp16 and cast to fp32 at load
                    (half the download size, fp32 compute -> runs on any CPU, identical quality to fp16 weights)
"""
import argparse
import shutil
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper, helper, TensorProto


def size_mb(p):
    return Path(p).stat().st_size / 2**20


def quant_dynamic(src, dst, op_types):
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from onnxruntime.quantization.shape_inference import quant_pre_process

    pre = Path(dst).with_suffix(".pre.onnx")
    try:
        quant_pre_process(str(src), str(pre), skip_symbolic_shape=True)
        inp = pre
    except Exception as e:  # pre-processing is an optimisation only
        print(f"    (pre-process skipped: {e.__class__.__name__})")
        inp = src
    quantize_dynamic(str(inp), str(dst), op_types_to_quantize=op_types, weight_type=QuantType.QInt8,
                     per_channel=True, reduce_range=False)
    if pre.exists():
        pre.unlink()


def to_fp16(src, dst):
    from onnxconverter_common import float16

    m = onnx.load(str(src))
    # keep_io_types: float32 in/out. RandomNormalLike / Range / cumulative phase maths stay fp32 for accuracy.
    m16 = float16.convert_float_to_float16(
        m, keep_io_types=True, disable_shape_infer=False,
        op_block_list=["RandomNormalLike", "RandomUniformLike", "RandomNormal", "RandomUniform",
                       "Range", "CumSum", "Mod", "Sin", "Cos", "Pow", "Log", "Exp", "Softmax", "Cast"],
    )
    onnx.save(m16, str(dst))


def weights_fp16_storage(src, dst):
    """Store float32 initializers as float16 + a Cast back to float32 (download size /2, compute unchanged)."""
    m = onnx.load(str(src))
    g = m.graph
    new_inits, casts = [], []
    for init in g.initializer:
        arr = numpy_helper.to_array(init)
        if arr.dtype == np.float32 and arr.size >= 1024:
            h = numpy_helper.from_array(arr.astype(np.float16), init.name + "__fp16")
            new_inits.append(h)
            casts.append(helper.make_node("Cast", [h.name], [init.name], to=TensorProto.FLOAT,
                                          name=init.name + "__cast"))
        else:
            new_inits.append(init)
    del g.initializer[:]
    g.initializer.extend(new_inits)
    nodes = list(g.node)
    del g.node[:]
    g.node.extend(casts + nodes)
    onnx.save(m, str(dst))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default="exports/fp32")
    ap.add_argument("--voice", default="singerA")
    ap.add_argument("--out-root", default="exports")
    a = ap.parse_args()
    src = Path(a.src)
    root = Path(a.out_root)
    gen = f"{a.voice}_gen"

    i8 = root / "int8"
    i8.mkdir(parents=True, exist_ok=True)
    for stem in ("hubert_base", "fcpe"):
        print(f"[int8] {stem}: dynamic int8 MatMul/Gemm + fp16 storage for other weights")
        tmp = i8 / f"{stem}.q.onnx"
        quant_dynamic(src / f"{stem}.onnx", tmp, ["MatMul", "Gemm"])
        weights_fp16_storage(tmp, i8 / f"{stem}.onnx")
        tmp.unlink()
    print(f"[int8] {gen}: fp16")
    to_fp16(src / f"{gen}.onnx", i8 / f"{gen}.onnx")
    shutil.copy(src / f"{gen}.json", i8 / f"{gen}.json")

    w16 = root / "w16"
    w16.mkdir(parents=True, exist_ok=True)
    for stem in ("hubert_base", "fcpe", gen):
        print(f"[w16] {stem}: fp16 weight storage")
        weights_fp16_storage(src / f"{stem}.onnx", w16 / f"{stem}.onnx")
    shutil.copy(src / f"{gen}.json", w16 / f"{gen}.json")

    print("\nSizes (MB):")
    print(f"  {'graph':<18}{'fp32':>8}{'w16':>8}{'int8':>8}")
    tot = [0, 0, 0]
    for stem in ("hubert_base", "fcpe", gen):
        s = [size_mb(d / f"{stem}.onnx") for d in (src, w16, i8)]
        tot = [x + y for x, y in zip(tot, s)]
        print(f"  {stem:<18}{s[0]:>8.1f}{s[1]:>8.1f}{s[2]:>8.1f}")
    print(f"  {'TOTAL':<18}{tot[0]:>8.1f}{tot[1]:>8.1f}{tot[2]:>8.1f}")


if __name__ == "__main__":
    main()
