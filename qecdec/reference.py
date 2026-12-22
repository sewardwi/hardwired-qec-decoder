"""Reference PyMatching results, as exact counts, for tests and sweep checks.

For each noise model (`qecdec.sim.NOISE_MODELS`): rotated memory-Z, rounds = d, 10^6 shots,
seed 1, decoded with PyMatching. Stim 1.16.0, PyMatching 2.4.0, arm64 macOS.

- "uniform" is the docs/PLAN.md §2 table, measured by the standalone script
  reference/baseline_numbers.py (which doesn't use this package).
- The SI1000 models ("si1000", "si1000-cz", "si1000-cz-var") were measured with this
  package's own circuits (`qecdec.sim.make_circuit`).

To re-measure both and compare with the stored counts:

    uv run python -m qecdec.reference
"""

REFERENCE_SHOTS = 1_000_000
REFERENCE_SEED = 1

# noise -> (d, p) -> PyMatching logical failures out of REFERENCE_SHOTS.
REFERENCE_FAILURES: dict[str, dict[tuple[int, float], int]] = {
    "uniform": {
        (3, 0.001): 780,
        (3, 0.003): 6_540,
        (3, 0.005): 17_004,
        (3, 0.01): 58_933,
        (5, 0.001): 128,
        (5, 0.003): 3_228,
        (5, 0.005): 14_146,
        (5, 0.01): 84_268,
    },
    "si1000": {
        (3, 0.001): 2_526,
        (3, 0.002): 9_503,
        (3, 0.003): 20_423,
        (3, 0.005): 51_298,
        (5, 0.001): 537,
        (5, 0.002): 4_144,
        (5, 0.003): 13_073,
        (5, 0.005): 52_768,
    },
    "si1000-cz": {
        (3, 0.001): 2_691,
        (3, 0.002): 10_279,
        (3, 0.003): 22_147,
        (3, 0.005): 55_252,
        (5, 0.001): 655,
        (5, 0.002): 4_911,
        (5, 0.003): 15_217,
        (5, 0.005): 60_332,
    },
    "si1000-cz-var": {
        (3, 0.001): 3_109,
        (3, 0.002): 12_073,
        (3, 0.003): 25_678,
        (3, 0.005): 63_509,
        (5, 0.001): 634,
        (5, 0.002): 4_685,
        (5, 0.003): 14_954,
        (5, 0.005): 59_207,
    },
}

# noise -> (d, p) -> shots with no detection events at all, out of REFERENCE_SHOTS.
REFERENCE_TRIVIAL: dict[str, dict[tuple[int, float], int]] = {
    "uniform": {
        (3, 0.001): 842_784,
        (3, 0.003): 598_561,
        (3, 0.005): 425_480,
        (3, 0.01): 181_627,
        (5, 0.001): 422_257,
        (5, 0.003): 75_861,
        (5, 0.005): 13_561,
        (5, 0.01): 211,
    },
    "si1000": {
        (3, 0.001): 707_255,
        (3, 0.002): 499_227,
        (3, 0.003): 353_347,
        (3, 0.005): 176_545,
        (5, 0.001): 191_555,
        (5, 0.002): 36_640,
        (5, 0.003): 6_991,
        (5, 0.005): 260,
    },
    "si1000-cz": {
        (3, 0.001): 696_933,
        (3, 0.002): 486_232,
        (3, 0.003): 339_698,
        (3, 0.005): 165_762,
        (5, 0.001): 178_457,
        (5, 0.002): 31_949,
        (5, 0.003): 5_847,
        (5, 0.005): 181,
    },
    "si1000-cz-var": {
        (3, 0.001): 685_650,
        (3, 0.002): 469_486,
        (3, 0.003): 322_310,
        (3, 0.005): 151_274,
        (5, 0.001): 167_947,
        (5, 0.002): 28_192,
        (5, 0.003): 4_738,
        (5, 0.005): 144,
    },
}

POINTS = {
    "uniform": [(d, p) for d in (3, 5) for p in (0.001, 0.003, 0.005, 0.01)],
    **{noise: [(d, p) for d in (3, 5) for p in (0.001, 0.002, 0.003, 0.005)]
       for noise in ("si1000", "si1000-cz", "si1000-cz-var")},
}


def measure(noise: str, d: int, p: float) -> tuple[int, int]:
    """(PyMatching failures, zero-event shots) out of REFERENCE_SHOTS, seed REFERENCE_SEED."""
    import numpy as np

    from qecdec.baselines import PyMatchingDecoder
    from qecdec.sim import detector_error_model, make_circuit, sample

    circuit = make_circuit(d, d, p, noise)
    dets, obs = sample(circuit, REFERENCE_SHOTS, REFERENCE_SEED)
    pred = PyMatchingDecoder(detector_error_model(circuit)).decode_batch(dets)
    return int(np.count_nonzero(pred != obs)), int(np.count_nonzero(~dets.any(axis=1)))


if __name__ == "__main__":
    for noise, points in POINTS.items():
        for d, p in points:
            failures, trivial = measure(noise, d, p)
            stored = (REFERENCE_FAILURES.get(noise, {}).get((d, p)),
                      REFERENCE_TRIVIAL.get(noise, {}).get((d, p)))
            same = "same" if stored == (failures, trivial) else f"stored {stored}"
            print(f"{noise:>7} d={d} p={p:<6}: failures {failures:>6,}  zero-event "
                  f"{trivial:>7,}  ({same})", flush=True)
