import numpy as np
import pytest

from qecdec.evaluate import two_proportion_z
from qecdec.reference import REFERENCE_SHOTS, REFERENCE_TRIVIAL
from qecdec.sim import detector_error_model, make_circuit, sample

Z_MAX = 4.0  # |z| above this is a real mismatch, not noise (false alarm ~6e-5 per check)


@pytest.mark.parametrize("d, rounds", [(3, 1), (3, 3), (5, 5), (7, 2)])
def test_detector_count(d, rounds):
    # First round: one detector per Z stabilizer. Later rounds: one per stabilizer.
    # Final data measurement: one per Z stabilizer. Total (d^2 - 1) * rounds.
    circuit = make_circuit(d, rounds, 0.001)
    assert circuit.num_detectors == (d * d - 1) * rounds
    assert circuit.num_observables == 1


def test_project_sizes():
    # The NN input sizes the plan is built around (§2).
    assert make_circuit(3, 3, 0.001).num_detectors == 24
    assert make_circuit(5, 5, 0.001).num_detectors == 120


def test_sample_shapes_and_dtypes():
    circuit = make_circuit(3, 3, 0.005)
    dets, obs = sample(circuit, 1000, seed=0)
    assert dets.shape == (1000, 24) and dets.dtype == np.bool_
    assert obs.shape == (1000,) and obs.dtype == np.bool_


def test_seed_reproducible():
    circuit = make_circuit(3, 3, 0.005)
    a_dets, a_obs = sample(circuit, 5000, seed=7)
    b_dets, b_obs = sample(circuit, 5000, seed=7)
    c_dets, _ = sample(circuit, 5000, seed=8)
    assert np.array_equal(a_dets, b_dets) and np.array_equal(a_obs, b_obs)
    assert not np.array_equal(a_dets, c_dets)


def test_noiseless_circuit_has_no_events():
    dets, obs = sample(make_circuit(3, 3, 0.0), 1000, seed=0)
    assert not dets.any() and not obs.any()


def test_dem_matches_plain_decomposition():
    # sim.detector_error_model() builds the DEM the way Sinter does. For these circuits
    # that's identical to the plain decompose_errors=True model the §2 table used.
    circuit = make_circuit(3, 3, 0.005)
    assert detector_error_model(circuit) == circuit.detector_error_model(decompose_errors=True)


@pytest.mark.parametrize("d, p", sorted(REFERENCE_TRIVIAL))
def test_trivial_fraction_matches_reference(d, p):
    # Fraction of shots with no detection events: checks the noise model alone, no decoder.
    shots = 200_000
    dets, _ = sample(make_circuit(d, d, p), shots, seed=2026)
    trivial = int(np.count_nonzero(~dets.any(axis=1)))
    z = two_proportion_z(trivial, shots, REFERENCE_TRIVIAL[d, p], REFERENCE_SHOTS)
    assert abs(z) < Z_MAX, f"trivial fraction {trivial / shots:.4f}, z = {z:.1f}"
