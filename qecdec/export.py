"""Phase 3 exports for the RTL (Phase 4): integer weights, test vectors, and QONNX.

- `GoldenModel.save` (in `qecdec.golden`) writes the integer weights, biases, shifts and
  widths as JSON. That file plus `qecdec/golden.py` is the full spec.
- `write_test_vectors` writes `$readmemh` files: inputs, the expected flip, and the expected
  output accumulator, for the all-zero, all-one and single-bit inputs, uniformly random
  inputs, and Stim shots at several p.
- `write_qonnx` exports the Brevitas model to QONNX, for hls4ml (Phase 4, Track A).

Input words: bit i is detection event i (detector index i in Stim's order), so the hex word
is the testbench's `in_dets` bus with `in_dets[i]` = detector i.
"""

import csv
import warnings
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import torch

from qecdec.golden import GoldenModel, pack_words, unpack_words


def vector_words(golden: GoldenModel, stim_dets: Mapping[str, np.ndarray], *, n_random: int,
                 seed: int) -> tuple[np.ndarray, list[str]]:
    """Input words for the test vectors and the category of each.

    Categories: "all-zero", "all-one", "single-bit" (one per input), "random" (uniformly
    random words, which exercise far more detection events than real shots do), and one per
    entry of `stim_dets` (its key, e.g. "stim p=0.3%"), with the shots in the order given.
    """
    n = golden.n_inputs
    groups = [("all-zero", np.array([0])), ("all-one", np.array([(1 << n) - 1])),
              ("single-bit", np.int64(1) << np.arange(n, dtype=np.int64)),
              ("random", np.random.default_rng(seed).integers(0, 1 << n, n_random))]
    groups += [(name, pack_words(dets)) for name, dets in stim_dets.items()]
    words = np.concatenate([w.astype(np.int64) for _, w in groups])
    categories = [name for name, w in groups for _ in range(len(w))]
    return words, categories


def write_test_vectors(golden: GoldenModel, words: np.ndarray, categories: list[str],
                       out_dir: str | Path) -> dict:
    """Write inputs.hex, expected_flip.hex, expected_acc.hex and vectors.csv to `out_dir`.

    Each .hex file has one value per line (with a `//` header, which $readmemh skips), so
    line k of every file is vector k. The accumulator is two's complement at the output
    layer's width. Returns a summary.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    n = golden.n_inputs
    acc = golden.forward(unpack_words(words, n))
    flip = (acc > 0).astype(np.int64)
    acc_bits = golden.layers[-1].acc_bits
    in_digits, acc_digits = -(-n // 4), -(-acc_bits // 4)
    mask = (1 << acc_bits) - 1

    def write(name, header, values, digits):
        lines = [f"// {header}"] + [f"{int(v):0{digits}x}" for v in values]
        (out / name).write_text("\n".join(lines) + "\n")

    write("inputs.hex", f"{len(words)} input words, {n} bits: bit i = detection event i",
          words, in_digits)
    write("expected_flip.hex", "expected out_flip (1 = flip the logical observable)", flip, 1)
    write("expected_acc.hex", f"expected output accumulator, {acc_bits}-bit two's complement",
          acc & mask, acc_digits)
    with (out / "vectors.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["index", "category", "input_hex", "expected_flip", "expected_acc"])
        for i, (w, c, fl, a) in enumerate(zip(words, categories, flip, acc)):
            writer.writerow([i, c, f"{int(w):0{in_digits}x}", int(fl), int(a)])
    counts: dict[str, int] = {}
    for c in categories:
        counts[c] = counts.get(c, 0) + 1
    return {"vectors": len(words), "by_category": counts, "acc_bits": acc_bits,
            "flip_fraction": float(flip.mean())}


def read_hex(path: str | Path) -> np.ndarray:
    """Read a $readmemh file written by `write_test_vectors` (skips // comments)."""
    values = []
    for line in Path(path).read_text().splitlines():
        line = line.split("//")[0].strip()
        if line:
            values.append(int(line, 16))
    return np.array(values, dtype=np.int64)


def write_qonnx(model: torch.nn.Module, path: str | Path) -> None:
    """Export a `qecdec.quant.QuantMLP` to QONNX (Quant nodes carry the bit widths and scales)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from brevitas.export import export_qonnx

        export_qonnx(model.eval(), torch.zeros(1, model.n_inputs), export_path=str(path))
    # torch's exporter may put the weights in a side file (model.onnx.data); keep one file.
    import onnx

    path = Path(path)
    side = path.with_name(path.name + ".data")
    proto = onnx.load(str(path))  # loads any external data too
    onnx.save(proto, str(path), save_as_external_data=False)
    side.unlink(missing_ok=True)
