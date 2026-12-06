"""The reference table from docs/PLAN.md §2, as exact counts.

Measured with reference/baseline_numbers.py: `rotated_memory_z`, rounds = d, all four
noise knobs set to p, 10^6 shots, seed 1, Stim 1.16.0, PyMatching 2.4.0, arm64 macOS.
The counts are what that script's LERs and zero-event fractions round from.
"""

REFERENCE_SHOTS = 1_000_000

# (d, p) -> PyMatching logical failures out of REFERENCE_SHOTS.
REFERENCE_FAILURES: dict[tuple[int, float], int] = {
    (3, 0.001): 780,
    (3, 0.003): 6_540,
    (3, 0.005): 17_004,
    (3, 0.01): 58_933,
    (5, 0.001): 128,
    (5, 0.003): 3_228,
    (5, 0.005): 14_146,
    (5, 0.01): 84_268,
}

# (d, p) -> shots with no detection events at all, out of REFERENCE_SHOTS.
REFERENCE_TRIVIAL: dict[tuple[int, float], int] = {
    (3, 0.001): 842_784,
    (3, 0.003): 598_561,
    (3, 0.005): 425_480,
    (3, 0.01): 181_627,
    (5, 0.001): 422_257,
    (5, 0.003): 75_861,
    (5, 0.005): 13_561,
    (5, 0.01): 211,
}
