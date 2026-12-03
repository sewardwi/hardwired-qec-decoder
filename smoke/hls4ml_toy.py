"""Phase 0 smoke test: hls4ml conversion and C++ emulation, through both routes.

1. PyTorch frontend: a float 24-16-1 MLP, converted with ap_fixed<16,6>.
2. Brevitas -> QONNX -> hls4ml: the same shape, quantized (8-bit input, 4-bit weights).

Each model is compiled with hls_model.compile() and run with hls_model.predict() on 256
random binary inputs, then compared against PyTorch. Route 1 must match to within 0.01
(16-bit fixed point). Route 2 isn't bit-exact with default precision settings; that's a
known open issue (docs/PLAN.md §3, resolved in Phase 4), so it's reported, not failed.
Nothing is synthesized here: Vitis HLS runs on the cloud VM.

On macOS, hls4ml needs GCC (see tools/macos/g++):

    PATH="$PWD/tools/macos:$PATH" uv run python smoke/hls4ml_toy.py
"""

import os
import subprocess
import sys
import tempfile
import warnings

import numpy as np
import torch
import torch.nn as nn

warnings.filterwarnings("ignore")

import brevitas.nn as qnn  # noqa: E402
import hls4ml  # noqa: E402
from brevitas.export import export_qonnx  # noqa: E402
from qonnx.core.modelwrapper import ModelWrapper  # noqa: E402
from qonnx.transformation.channels_last import ConvertToChannelsLastAndClean  # noqa: E402
from qonnx.transformation.gemm_to_matmul import GemmToMatMul  # noqa: E402
from qonnx.util.cleanup import cleanup_model  # noqa: E402

PT_TOLERANCE = 0.01


def check_compiler() -> None:
    """hls4ml's build script calls `g++`; on macOS that must be GCC, not Apple clang."""
    version = subprocess.run(["g++", "--version"], capture_output=True, text=True).stdout
    print("g++ on PATH:", version.splitlines()[0] if version else "(none)")
    if sys.platform == "darwin" and "clang" in version.lower():
        sys.exit('FAIL: g++ is Apple clang. Run with PATH="$PWD/tools/macos:$PATH" (see README).')


def pytorch_route(x: np.ndarray, out_dir: str) -> float:
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(24, 16), nn.ReLU(), nn.Linear(16, 1)).eval()
    cfg = hls4ml.utils.config_from_pytorch_model(
        model, input_shape=(24,), granularity="name", backend="Vitis",
        default_precision="ap_fixed<16,6>")
    hls_model = hls4ml.converters.convert_from_pytorch_model(
        model, hls_config=cfg, output_dir=out_dir, backend="Vitis", io_type="io_parallel")
    hls_model.compile()
    ref = model(torch.from_numpy(x)).detach().numpy().ravel()
    got = np.asarray(hls_model.predict(x)).ravel()
    return float(np.max(np.abs(ref - got)))


def qonnx_route(x: np.ndarray, out_dir: str) -> float:
    torch.manual_seed(0)
    model = nn.Sequential(
        qnn.QuantIdentity(bit_width=8, return_quant_tensor=True),
        qnn.QuantLinear(24, 16, bias=True, weight_bit_width=4, return_quant_tensor=True),
        qnn.QuantReLU(bit_width=4, return_quant_tensor=True),
        qnn.QuantLinear(16, 1, bias=True, weight_bit_width=4)).eval()
    onnx_path = os.path.join(out_dir, "model.onnx")
    os.makedirs(out_dir)
    export_qonnx(model, torch.randn(1, 24), export_path=onnx_path)
    mw = cleanup_model(ModelWrapper(onnx_path))
    mw = mw.transform(ConvertToChannelsLastAndClean())
    mw = cleanup_model(mw.transform(GemmToMatMul()))
    cfg = hls4ml.utils.config.config_from_onnx_model(
        mw, granularity="name", backend="Vitis", default_precision="fixed<16,6>")
    hls_model = hls4ml.converters.convert_from_onnx_model(
        mw, output_dir=os.path.join(out_dir, "hls"), io_type="io_parallel",
        backend="Vitis", hls_config=cfg)
    hls_model.compile()
    ref = model(torch.from_numpy(x)).detach().numpy().ravel()
    got = np.asarray(hls_model.predict(x)).ravel()
    return float(np.max(np.abs(ref - got)))


def main() -> int:
    check_compiler()
    x = (np.random.default_rng(0).random((256, 24)) < 0.1).astype(np.float32)
    with tempfile.TemporaryDirectory(prefix="hls4ml_smoke_") as tmp:
        pt_diff = pytorch_route(x, os.path.join(tmp, "pt"))
        qonnx_diff = qonnx_route(x, os.path.join(tmp, "qonnx"))

    print(f"\nhls4ml {hls4ml.__version__}")
    print(f"PyTorch route: max |hls4ml - torch|    = {pt_diff:.4f}  (tolerance {PT_TOLERANCE})")
    print(f"QONNX route:   max |hls4ml - brevitas| = {qonnx_diff:.4f}  "
          "(not bit-exact by default; known issue, PLAN.md §3)")
    if pt_diff > PT_TOLERANCE:
        print("FAIL: hls4ml toy, PyTorch route outside tolerance")
        return 1
    print("PASS: hls4ml toy, both routes compile and run")
    return 0


if __name__ == "__main__":
    sys.exit(main())
