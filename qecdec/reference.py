"""Reference PyMatching results, as exact counts, for tests and sweep checks.

For each noise model (`qecdec.sim.NOISE_MODELS`): rotated memory-Z, rounds = d, 10^6 shots,
seed 1, decoded with PyMatching. Stim 1.16.0, PyMatching 2.4.0, arm64 macOS.

- "uniform" is the docs/PLAN.md §2 table, measured by the standalone script
  reference/baseline_numbers.py (which doesn't use this package).
- "si1000" was measured with this package's SI1000 circuits (`qecdec.sim.si1000`).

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
}

POINTS = {
    "uniform": [(d, p) for d in (3, 5) for p in (0.001, 0.003, 0.005, 0.01)],
    "si1000": [(d, p) for d in (3, 5) for p in (0.001, 0.002, 0.003, 0.005)],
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
            stored = (REFERENCE_FAILURES[noise].get((d, p)), REFERENCE_TRIVIAL[noise].get((d, p)))
            same = "same" if stored == (failures, trivial) else f"stored {stored}"
            print(f"{noise:>7} d={d} p={p:<6}: failures {failures:>6,}  zero-event "
                  f"{trivial:>7,}  ({same})", flush=True)
