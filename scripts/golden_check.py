"""Phase 3: verify the chosen quantized model's golden model and write the RTL exports.

Takes the model scripts/quant_sweep.py chose (results/<noise>/quant/quant.json, "chosen"), or
--model NAME for any model kept in results/<noise>/quant/models/. Then:

1. Stim shots: the golden model against the Brevitas model on 10^6 fresh shots (split
   "golden", spread evenly over the test p values). The integer output accumulator must
   equal the Brevitas logit × 2^acc_exp on every shot, not just agree in sign.
2. Exhaustive (d = 3): all 2^24 inputs, the golden truth table against the Brevitas
   model's decisions. The truth table (2 MiB, bit-packed; `GoldenModel.truth_table`) is
   saved to --table-dir (default runs/golden/<noise>/, not committed) and its SHA-256 is
   recorded, so Phase 4 can regenerate and check it.
3. Exports, to --out-dir (default results/<noise>/golden/):
     weights.json        the golden model: integer weights, biases, shifts, widths
     model.onnx          QONNX, for hls4ml (Phase 4, Track A); run with qonnx's executor on
                         every test vector, it must reproduce the golden logits exactly
     inputs.hex, expected_flip.hex, expected_acc.hex, vectors.csv
                         $readmemh test vectors (`qecdec.export.write_test_vectors`)
     golden_check.json   the run record: checks, hashes, versions, git commit

Exits nonzero if any check fails.

    uv run scripts/golden_check.py       # ~3 min
"""

import argparse
import datetime
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch

from qecdec.data import EXPERIMENTS, fixed_shots
from qecdec.export import read_hex, vector_words, write_qonnx, write_test_vectors
from qecdec.golden import GoldenModel, unpack_words
from qecdec.quant import load_quant_checkpoint
from qecdec.sim import DEFAULT_NOISE, NOISE_MODELS

D = 3
GOLDEN_SHOTS = 10**6
VECTOR_SHOTS_PER_P = 500
VECTOR_RANDOM = 1000


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--noise", choices=NOISE_MODELS, default=DEFAULT_NOISE)
    ap.add_argument("--model", help="a model in results/<noise>/quant/models/ (default: chosen)")
    ap.add_argument("--quant-dir", type=Path, help="the sweep's output (default "
                    "results/<noise>/quant)")
    ap.add_argument("--out-dir", type=Path, help="default results/<noise>/golden")
    ap.add_argument("--table-dir", type=Path, help="default runs/golden/<noise>")
    args = ap.parse_args()
    quant_dir = args.quant_dir or Path("results") / args.noise / "quant"
    if args.model is None:
        args.model = json.loads((quant_dir / "quant.json").read_text())["chosen"]
    args.checkpoint = quant_dir / "models" / f"{args.model}.pt"
    args.out_dir = args.out_dir or Path("results") / args.noise / "golden"
    args.table_dir = args.table_dir or Path("runs/golden") / args.noise
    return args


def git_state() -> dict:
    def git(*args):
        return subprocess.run(["git", *args], capture_output=True, text=True).stdout.strip()
    return {"commit": git("rev-parse", "HEAD") or None, "dirty": bool(git("status", "--porcelain"))}


def brevitas_logits(model, x: np.ndarray, batch: int = 2**18) -> np.ndarray:
    out = []
    with torch.no_grad():
        for i in range(0, len(x), batch):
            out.append(model(torch.from_numpy(x[i:i + batch].astype(np.float32))).double().numpy())
    return np.concatenate(out)


def check_stim_shots(model, golden: GoldenModel, noise: str) -> dict:
    """Golden vs. Brevitas on GOLDEN_SHOTS fresh shots, split evenly over the test p."""
    ps = EXPERIMENTS[noise].test_ps
    shares = [GOLDEN_SHOTS // len(ps) + (i < GOLDEN_SHOTS % len(ps)) for i in range(len(ps))]
    shots = mismatches = flips = 0
    acc_exp = int(golden.layers[-1].acc_exp[0])
    for p, n in zip(ps, shares):
        ts = fixed_shots(D, p, n, noise=noise, split="golden")
        x = ts.dets.astype(np.uint8)
        acc = golden.forward(x)
        brevitas = brevitas_logits(model, x)
        mismatches += int(np.count_nonzero(np.ldexp(brevitas, acc_exp) != acc))
        shots += len(x)
        flips += int(np.count_nonzero(acc > 0))
    return {"shots": shots, "per_p": dict(zip(map(str, ps), shares)), "mismatches": mismatches,
            "flip_fraction": flips / shots, "compared": "output accumulator, exactly"}


def check_exhaustive(model, golden: GoldenModel, table_path: Path) -> dict:
    """All 2^n inputs: the golden truth table vs. the Brevitas model's decisions."""
    n = golden.n_inputs
    t = time.time()
    table = golden.truth_table()
    golden_seconds = time.time() - t
    words = np.arange(1 << n, dtype=np.int64)
    brevitas = np.empty(1 << n, dtype=bool)
    chunk = 2**18
    for start in range(0, 1 << n, chunk):
        x = unpack_words(words[start:start + chunk], n)
        brevitas[start:start + chunk] = brevitas_logits(model, x) > 0
    mismatches = int(np.count_nonzero(
        np.unpackbits(table, bitorder="little")[:1 << n].astype(bool) != brevitas))
    table_path.parent.mkdir(parents=True, exist_ok=True)
    table_path.write_bytes(table.tobytes())
    return {"inputs": 1 << n, "mismatches": mismatches, "flip_fraction": float(brevitas.mean()),
            "truth_table": str(table_path), "truth_table_bytes": len(table),
            "truth_table_sha256": hashlib.sha256(table.tobytes()).hexdigest(),
            "format": "bit v (byte v >> 3, bit v & 7) = flip for input word v; bit i of v = "
                      "detection event i", "golden_seconds": round(golden_seconds, 1)}


def check_qonnx(path: Path, golden: GoldenModel, words: np.ndarray) -> dict:
    """Run the QONNX file with qonnx's executor; it must give the golden logits exactly."""
    import onnx
    from qonnx.core.modelwrapper import ModelWrapper
    from qonnx.core.onnx_exec import execute_onnx
    from qonnx.util.cleanup import cleanup_model

    mw = cleanup_model(ModelWrapper(str(path)))
    inp, out = mw.graph.input[0].name, mw.graph.output[0].name
    x = unpack_words(words, golden.n_inputs).astype(np.float32)
    got = np.array([float(np.asarray(execute_onnx(mw, {inp: x[i:i + 1]})[out]).ravel()[0])
                    for i in range(len(x))])
    want = golden.logits(x.astype(np.uint8))
    quant_nodes = [{a.name: (v.decode() if isinstance(v := onnx.helper.get_attribute_value(a),
                                                       bytes) else v) for a in node.attribute}
                   for node in mw.graph.node if node.op_type == "Quant"]
    return {"vectors": len(x), "mismatches": int(np.count_nonzero(got != want)),
            "ops": [node.op_type for node in mw.graph.node],
            "quant_rounding_modes": sorted({q.get("rounding_mode") for q in quant_nodes})}


def main() -> int:
    args = parse_args()
    git = git_state()  # before writing any outputs
    start = time.time()
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model, ckpt = load_quant_checkpoint(args.checkpoint)
    golden = model.to_golden()
    stored = GoldenModel.load(args.checkpoint.with_suffix(".json"))
    same_as_stored = stored.to_dict() == golden.to_dict()
    print(f"Model: {args.model}\n  {golden.cost()}\n  golden model matches the sweep's "
          f"{args.checkpoint.with_suffix('.json').name}: {same_as_stored}", flush=True)

    print(f"1. Golden vs. Brevitas on {GOLDEN_SHOTS:,} fresh Stim shots ...", flush=True)
    stim_check = check_stim_shots(model, golden, args.noise)
    print(f"   {stim_check['mismatches']} mismatches in {stim_check['shots']:,} shots", flush=True)

    print(f"2. Exhaustive: all 2^{golden.n_inputs} inputs ...", flush=True)
    table_path = args.table_dir / args.model / "truth_table.bin"
    exhaustive = check_exhaustive(model, golden, table_path)
    print(f"   {exhaustive['mismatches']} mismatches in {exhaustive['inputs']:,} inputs; truth "
          f"table {exhaustive['truth_table_sha256'][:16]}... -> {table_path}", flush=True)

    print(f"3. Exports to {args.out_dir}/ ...", flush=True)
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    golden.save(out / "weights.json", model=args.model, noise=args.noise,
                config=ckpt["config"], parent_config=ckpt["parent_config"],
                spec="qecdec/golden.py (module docstring)")
    stim_sets = {f"stim p={p * 100:g}%": fixed_shots(D, p, VECTOR_SHOTS_PER_P, noise=args.noise,
                                                     split="vectors").dets
                 for p in EXPERIMENTS[args.noise].test_ps}
    words, categories = vector_words(golden, stim_sets, n_random=VECTOR_RANDOM, seed=0)
    vectors = write_test_vectors(golden, words, categories, out)
    vectors_ok = bool(np.array_equal(read_hex(out / "inputs.hex"), words))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        write_qonnx(model, out / "model.onnx")
    print(f"   {vectors['vectors']:,} test vectors; running the QONNX model on them ...",
          flush=True)
    qonnx_check = check_qonnx(out / "model.onnx", golden, words)
    print(f"   QONNX: {qonnx_check['mismatches']} mismatches in {qonnx_check['vectors']:,} "
          f"vectors (rounding modes {qonnx_check['quant_rounding_modes']})", flush=True)

    passed = (same_as_stored and stim_check["mismatches"] == 0
              and exhaustive["mismatches"] == 0 and qonnx_check["mismatches"] == 0 and vectors_ok)
    record = {
        "script": "scripts/golden_check.py",
        "argv": sys.argv[1:],
        "model": args.model,
        "checkpoint": str(args.checkpoint),
        "noise": args.noise,
        "golden": {"cost": golden.cost(),
                   "layers": [{"n_in": layer.n_in, "n_out": layer.n_out,
                               "weight_bits": layer.weight_bits, "in_bits": layer.in_bits,
                               "act_bits": layer.act_bits, "acc_bits": layer.acc_bits,
                               "nonzero_weights": layer.nonzero,
                               "shifts": None if layer.shift is None
                               else sorted(set(layer.shift.tolist()))}
                              for layer in golden.layers]},
        "matches_sweep_json": same_as_stored,
        "stim_shots": stim_check,
        "exhaustive": exhaustive,
        "test_vectors": vectors,
        "qonnx": qonnx_check,
        "passed": passed,
        "versions": {"python": platform.python_version(), "torch": str(torch.__version__),
                     "numpy": np.__version__},
        "machine": {"platform": platform.platform(), "arch": platform.machine()},
        "git": git,
        "finished": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "wall_seconds": round(time.time() - start, 1),
    }
    (out / "golden_check.json").write_text(json.dumps(record, indent=2) + "\n")
    print(f"\n{'PASS' if passed else 'FAIL'} in {time.time() - start:.0f} s: golden model = "
          "Brevitas model on every Stim shot and every possible input; QONNX = golden")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
