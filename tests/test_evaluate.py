import math

import numpy as np
import pytest

from qecdec.baselines import NoFlipDecoder, PyMatchingDecoder
from qecdec.evaluate import (
    LerResult,
    SinterDecoder,
    crossing_point,
    decode_shots,
    evaluate,
    ler_per_round,
    paired_z,
    shots_for_failures,
    sweep,
    two_proportion_z,
    wilson_interval,
)
from qecdec.reference import REFERENCE_FAILURES, REFERENCE_SHOTS
from qecdec.sim import detector_error_model, make_circuit, sample


def test_wilson_known_value():
    lo, hi = wilson_interval(50, 100)
    assert lo == pytest.approx(0.4038, abs=1e-4)
    assert hi == pytest.approx(0.5962, abs=1e-4)


def test_wilson_edges():
    z2 = 1.959963984540054**2
    lo, hi = wilson_interval(0, 1000)
    assert lo == pytest.approx(0.0, abs=1e-15) and hi == pytest.approx(z2 / (1000 + z2))
    lo, hi = wilson_interval(1000, 1000)
    assert hi == pytest.approx(1.0) and lo == pytest.approx(1 - z2 / (1000 + z2))
    with pytest.raises(ValueError):
        wilson_interval(5, 0)


def test_wilson_contains_estimate_and_narrows():
    lo1, hi1 = wilson_interval(10, 1_000)
    lo2, hi2 = wilson_interval(1_000, 100_000)
    assert lo1 < 0.01 < hi1 and lo2 < 0.01 < hi2
    assert hi2 - lo2 < hi1 - lo1


def test_ler_per_round():
    assert ler_per_round(0.03, 1) == pytest.approx(0.03)
    assert ler_per_round(0.0, 5) == 0.0
    assert ler_per_round(0.5, 3) == pytest.approx(0.5)
    assert ler_per_round(0.7, 3) == pytest.approx(0.5)  # no information left
    # Inverse of P_L = (1 - (1 - 2 eps)^r) / 2.
    eps, r = 0.004, 5
    p_shot = (1 - (1 - 2 * eps) ** r) / 2
    assert ler_per_round(p_shot, r) == pytest.approx(eps)
    # Vectorized.
    assert np.allclose(ler_per_round(np.array([0.0, p_shot]), r), [0.0, eps])


def test_shots_for_failures():
    assert shots_for_failures(1e-4) == 1_000_000
    assert shots_for_failures(0.01, failures=1000) == 100_000


def test_two_proportion_z():
    assert two_proportion_z(100, 10_000, 100, 10_000) == 0.0
    assert two_proportion_z(0, 100, 0, 100) == 0.0
    # 1% vs 2% at 10k shots each: (0.01 - 0.02) / sqrt(0.0099/1e4 + 0.0196/1e4).
    assert two_proportion_z(100, 10_000, 200, 10_000) == pytest.approx(-0.01 / math.sqrt(2.95e-6))


def test_paired_z():
    a = np.array([True, True, True, False, False, True])
    b = np.array([True, False, False, False, True, True])
    # a fails alone on 2 shots, b alone on 1: z = (2 - 1) / sqrt(3), positive (b is better).
    assert paired_z(a, b) == pytest.approx(1 / math.sqrt(3))
    assert paired_z(b, a) == pytest.approx(-1 / math.sqrt(3))
    assert paired_z(a, a) == 0.0


def test_crossing_point():
    ps = [0.001, 0.01]
    # Two straight lines in log-log that cross at sqrt(0.001 * 0.01) ~ 0.00316.
    assert crossing_point(ps, [1e-3, 1e-1], [1e-4, 1.0]) == pytest.approx(math.sqrt(1e-5))
    assert crossing_point(ps, [1e-3, 1e-2], [1e-4, 1e-3]) is None
    assert crossing_point([0.001, 0.002, 0.003], [1, 2, 3], [0.5, 2, 4]) == 0.002


def test_ler_result_row():
    r = LerResult("x", d=3, rounds=3, p=0.005, shots=1000, failures=20, seconds=0.1)
    row = r.row()
    assert row["ler"] == 0.02 and row["ler_lo"] < 0.02 < row["ler_hi"]
    assert row["ler_per_round"] == pytest.approx(ler_per_round(0.02, 3))
    assert row["ler_per_round_lo"] < row["ler_per_round"] < row["ler_per_round_hi"]


def test_evaluate_uses_same_shots_for_every_decoder():
    d, rounds, p, shots, seed = 3, 3, 0.01, 20_000, 5
    results = evaluate({"pm": PyMatchingDecoder, "none": NoFlipDecoder}, d, rounds, p, shots, seed)
    _, obs = sample(make_circuit(d, rounds, p), shots, seed)
    # NoFlip fails exactly where the observable flipped, on the very shots evaluate() drew.
    assert results["none"].failures == int(obs.sum())
    assert results["pm"].shots == results["none"].shots == shots
    assert results["pm"].failures < results["none"].failures


def test_decode_shots_takes_factories_or_built_decoders():
    circuit = make_circuit(3, 3, 0.01)
    dem = detector_error_model(circuit)
    dets, obs = sample(circuit, 10_000, seed=4)
    built = PyMatchingDecoder(dem)
    results, failed = decode_shots({"factory": PyMatchingDecoder, "built": built,
                                    "none": NoFlipDecoder}, dem, dets, obs, d=3, rounds=3, p=0.01)
    assert np.array_equal(failed["factory"], failed["built"])
    assert np.array_equal(failed["none"], obs)
    assert results["built"].failures == int(failed["built"].sum())
    assert results["built"].shots == 10_000 and results["built"].p == 0.01


def test_sinter_adapter_bit_packing():
    # Sinter hands decoders little-endian bit-packed data. The adapter must decode it to
    # the same predictions as calling the decoder directly.
    circuit = make_circuit(3, 3, 0.01)
    dem = detector_error_model(circuit)
    dets, _ = sample(circuit, 5000, seed=3)
    packed = np.packbits(dets, axis=1, bitorder="little")
    compiled = SinterDecoder(PyMatchingDecoder).compile_decoder_for_dem(dem=dem)
    out = compiled.decode_shots_bit_packed(bit_packed_detection_event_data=packed)
    assert out.shape == (5000, 1) and out.dtype == np.uint8
    direct = PyMatchingDecoder(dem).decode_batch(dets)
    assert np.array_equal(np.unpackbits(out, axis=1, count=1, bitorder="little")[:, 0], direct)


def test_sweep_small():
    results = sweep({"pymatching": PyMatchingDecoder}, ds=[3], ps=[0.005, 0.01],
                    max_shots=50_000, max_errors=1_000, num_workers=2, noise="uniform")
    assert [(r.decoder, r.d, r.rounds, r.p) for r in results] == [
        ("pymatching", 3, 3, 0.005), ("pymatching", 3, 3, 0.01)]
    for r in results:
        assert 0 < r.shots <= 50_000 + 10_000  # Sinter may overshoot by part of a batch
        ref = REFERENCE_FAILURES["uniform"][r.d, r.p]
        z = two_proportion_z(r.failures, r.shots, ref, REFERENCE_SHOTS)
        assert abs(z) < 4.0, f"p={r.p}: LER {r.ler:.3e} vs {ref / REFERENCE_SHOTS:.3e}, z={z:.1f}"
