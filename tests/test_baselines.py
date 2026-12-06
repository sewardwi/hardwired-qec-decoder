import numpy as np
import pytest

from qecdec.baselines import PyMatchingDecoder
from qecdec.evaluate import evaluate, shots_for_failures, two_proportion_z
from qecdec.reference import REFERENCE_FAILURES, REFERENCE_SHOTS
from qecdec.sim import detector_error_model, make_circuit

Z_MAX = 4.0  # |z| above this is a real mismatch, not noise (false alarm ~6e-5 per check)


@pytest.mark.parametrize("d", [3, 5])
def test_all_zero_syndrome_predicts_no_flip(d):
    circuit = make_circuit(d, d, 0.005)
    decoder = PyMatchingDecoder(detector_error_model(circuit))
    pred = decoder.decode_batch(np.zeros((4, circuit.num_detectors), dtype=bool))
    assert pred.shape == (4,) and pred.dtype == np.bool_
    assert not pred.any()


@pytest.mark.parametrize("d, p", sorted(REFERENCE_FAILURES))
def test_pymatching_ler_matches_reference(d, p):
    # The §2 table came from an arm64 Mac; CI runs on x86 Linux, where the same seed gives
    # different shots. So compare within error bars: about 1000 expected failures per
    # point, capped at 10^6 shots to keep the run short.
    ref_ler = REFERENCE_FAILURES[d, p] / REFERENCE_SHOTS
    shots = min(1_000_000, max(20_000, shots_for_failures(ref_ler, failures=1000)))
    result = evaluate({"pymatching": PyMatchingDecoder}, d, d, p, shots, seed=2026)["pymatching"]
    z = two_proportion_z(result.failures, result.shots, REFERENCE_FAILURES[d, p], REFERENCE_SHOTS)
    assert abs(z) < Z_MAX, f"LER {result.ler:.3e} vs reference {ref_ler:.3e}, z = {z:.1f}"


def test_threshold_crossing():
    # Phase 1 exit criterion: the d=3 and d=5 curves cross between p = 0.5% and 1%.
    # Below threshold the larger code is better; above it, worse.
    def ler(d, p, shots):
        return evaluate({"pymatching": PyMatchingDecoder}, d, d, p, shots, seed=11)["pymatching"]

    for p, shots, d5_better in [(0.005, 200_000, True), (0.01, 50_000, False)]:
        d3, d5 = ler(3, p, shots), ler(5, p, shots)
        z = two_proportion_z(d3.failures, d3.shots, d5.failures, d5.shots)
        assert (z > Z_MAX) if d5_better else (z < -Z_MAX), (
            f"p={p}: d=3 LER {d3.ler:.3e}, d=5 LER {d5.ler:.3e}, z = {z:.1f}")
