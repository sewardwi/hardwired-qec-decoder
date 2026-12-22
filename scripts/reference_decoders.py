"""Regenerates the docs/PLAN.md §2 "Headroom above PyMatching" tables, for one noise model.

1. Correlated vs. plain PyMatching at d = 3 and 5 (the `qecdec.reference` points), on the
   same seeded shots: seed 7, enough for about 3,000 plain-matching failures, capped at
   5×10^6.
2. The d=3 lookup table vs. PyMatching, on Phase 2's fixed test sets
   (`qecdec.data.fixed_shots`), which are independent of the table's training shots.

Writes results/<noise>/reference_decoders.csv and prints both tables.

    uv run scripts/reference_decoders.py                  # the default noise model
    uv run scripts/reference_decoders.py --noise uniform  # the §2 tables
"""

import argparse
import csv
import math
from pathlib import Path

from qecdec.baselines import CorrelatedMatchingDecoder, LookupTableDecoder, PyMatchingDecoder
from qecdec.data import EXPERIMENTS, fixed_shots
from qecdec.evaluate import decode_shots, paired_z
from qecdec.reference import REFERENCE_FAILURES, REFERENCE_SHOTS
from qecdec.sim import DEFAULT_NOISE, NOISE_MODELS, detector_error_model, make_circuit, sample


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--noise", choices=NOISE_MODELS, default=DEFAULT_NOISE)
    ap.add_argument("--lut-shots", type=lambda s: int(float(s)), default=10**8)
    ap.add_argument("--cache-dir", type=Path, default=Path(".cache/lut"))
    ap.add_argument("--out", type=Path, help="default results/<noise>/reference_decoders.csv")
    args = ap.parse_args()
    args.out = args.out or Path("results") / args.noise / "reference_decoders.csv"
    reference = REFERENCE_FAILURES[args.noise]
    rows = []

    print("Correlated vs. plain matching (same shots; paired z > 0: correlated is better)")
    print(f"{'d':>2} {'p':>6} {'shots':>10} {'plain':>10} {'correlated':>10} {'ratio':>6} {'z':>6}")
    for d, p in sorted(reference):
        ref_ler = reference[d, p] / REFERENCE_SHOTS
        shots = min(5_000_000, math.ceil(3000 / ref_ler))
        circuit = make_circuit(d, d, p, args.noise)
        dets, obs = sample(circuit, shots, seed=7)
        res, failed = decode_shots(
            {"pymatching": PyMatchingDecoder, "correlated_matching": CorrelatedMatchingDecoder},
            detector_error_model(circuit), dets, obs, d=d, rounds=d, p=p)
        plain, corr = res["pymatching"], res["correlated_matching"]
        z = paired_z(failed["pymatching"], failed["correlated_matching"])
        print(f"{d:>2} {p:>6.2%} {shots:>10,} {plain.ler:>10.3e} {corr.ler:>10.3e} "
              f"{corr.ler / plain.ler:>6.2f} {z:>+6.1f}", flush=True)
        for r in (plain, corr):
            rows.append({"table": "correlated", **r.row(),
                         "ratio_to_pymatching": r.ler / plain.ler,
                         "paired_z_vs_pymatching": 0.0 if r is plain else z})

    print("\nd=3 lookup table vs. PyMatching (fixed test sets; paired z > 0: table is better)")
    print(f"{'p':>6} {'shots':>10} {'PyMatching':>10} {'table':>10} {'lower by':>8} {'z':>6} "
          f"{'coverage':>8}")
    for p in EXPERIMENTS[args.noise].test_ps:
        ts = fixed_shots(3, p, noise=args.noise)
        lut = LookupTableDecoder(ts.dem, train_shots=args.lut_shots, cache_dir=args.cache_dir)
        res, failed = decode_shots({"pymatching": PyMatchingDecoder, "lookup_table": lut},
                                   ts.dem, ts.dets, ts.obs, d=3, rounds=3, p=p)
        pm, table = res["pymatching"], res["lookup_table"]
        z = paired_z(failed["pymatching"], failed["lookup_table"])
        coverage = lut.coverage(ts.dets)
        print(f"{p:>6.2%} {pm.shots:>10,} {pm.ler:>10.3e} {table.ler:>10.3e} "
              f"{1 - table.ler / pm.ler:>8.1%} {z:>+6.1f} {coverage:>8.2%}", flush=True)
        for r in (pm, table):
            rows.append({"table": "lookup", **r.row(), "ratio_to_pymatching": r.ler / pm.ler,
                         "paired_z_vs_pymatching": 0.0 if r is pm else z,
                         "lut_coverage": coverage if r is table else ""})

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with args.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, restval="")
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
