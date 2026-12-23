import collections

import numpy as np
import pytest
import stim

from qecdec.evaluate import two_proportion_z
from qecdec.reference import REFERENCE_SHOTS, REFERENCE_TRIVIAL
from qecdec.sim import NOISE_MODELS, detector_error_model, make_circuit, sample, si1000

Z_MAX = 4.0  # |z| above this is a real mismatch, not noise (false alarm ~6e-5 per check)


@pytest.mark.parametrize("noise", NOISE_MODELS)
@pytest.mark.parametrize("d, rounds", [(3, 1), (3, 3), (5, 5), (7, 2)])
def test_detector_count(d, rounds, noise):
    # First round: one detector per Z stabilizer. Later rounds: one per stabilizer.
    # Final data measurement: one per Z stabilizer. Total (d^2 - 1) * rounds.
    circuit = make_circuit(d, rounds, 0.001, noise)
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


@pytest.mark.parametrize("noise", NOISE_MODELS)
def test_noiseless_circuit_has_no_events(noise):
    dets, obs = sample(make_circuit(3, 3, 0.0, noise), 1000, seed=0)
    assert not dets.any() and not obs.any()


@pytest.mark.parametrize("noise", NOISE_MODELS)
def test_dem_matches_plain_decomposition(noise):
    # sim.detector_error_model() builds the DEM the way Sinter does. For these circuits
    # that's identical to the plain decompose_errors=True model the §2 table used.
    circuit = make_circuit(3, 3, 0.005, noise)
    assert detector_error_model(circuit) == circuit.detector_error_model(decompose_errors=True)


def test_unknown_noise_model_and_bad_p():
    with pytest.raises(ValueError):
        make_circuit(3, 3, 0.001, "sd6")
    with pytest.raises(ValueError):
        make_circuit(3, 3, 0.2, "si1000")  # measurement error 5p would be 100%


REFERENCE_POINTS = [(noise, d, p) for noise in NOISE_MODELS for d, p in sorted(REFERENCE_TRIVIAL[noise])]


@pytest.mark.parametrize("noise, d, p", REFERENCE_POINTS)
def test_trivial_fraction_matches_reference(noise, d, p):
    # Fraction of shots with no detection events: checks the noise model alone, no decoder.
    shots = 200_000
    dets, _ = sample(make_circuit(d, d, p, noise), shots, seed=2026)
    trivial = int(np.count_nonzero(~dets.any(axis=1)))
    z = two_proportion_z(trivial, shots, REFERENCE_TRIVIAL[noise][d, p], REFERENCE_SHOTS)
    assert abs(z) < Z_MAX, f"trivial fraction {trivial / shots:.4f}, z = {z:.1f}"


# --- SI1000 ---------------------------------------------------------------------------


def test_si1000_keeps_the_noiseless_circuit():
    base = stim.Circuit.generated("surface_code:rotated_memory_z", distance=3, rounds=3)
    assert make_circuit(3, 3, 0.002).without_noise() == base.flattened()


@pytest.mark.parametrize("d, rounds", [(3, 3), (5, 2)])
def test_si1000_noise_on_every_qubit_in_every_moment(d, rounds):
    # Re-derive the rules of Gidney et al. (2021), Table 1, moment by moment, and check that
    # each qubit gets exactly the noise its role calls for, and nothing else.
    p = 0.002
    base = stim.Circuit.generated("surface_code:rotated_memory_z", distance=d, rounds=rounds)
    noisy = si1000(base, p)
    qubits = sorted(set(noisy.get_final_qubit_coordinates()))

    moments, current = [], []
    for inst in noisy:
        if inst.name == "TICK":
            moments.append(current)
            current = []
        else:
            current.append(inst)
    moments.append(current)

    checked = 0
    for moment in moments:
        role, got = {}, collections.defaultdict(list)
        seen_measure = set()
        for inst in moment:
            targets = [t.value for t in inst.targets_copy() if t.is_qubit_target]
            if inst.name in ("DEPOLARIZE1", "DEPOLARIZE2", "X_ERROR"):
                ratio = round(inst.gate_args_copy()[0] / p, 6)
                for q in targets:
                    # Order matters for measurement: the 5p flip must come before it.
                    when = "after" if q in seen_measure else "before"
                    got[q].append((inst.name, ratio, when if inst.name == "X_ERROR" else ""))
            elif inst.name in ("M", "MR", "R", "H", "CX"):
                for q in targets:
                    role[q] = inst.name
                if inst.name in ("M", "MR", "R"):
                    seen_measure.update(targets)
        if not role:
            continue
        slow = any(r in ("M", "MR", "R") for r in role.values())
        for q in qubits:
            expected = {
                "CX": [("DEPOLARIZE2", 1.0, "")],
                "H": [("DEPOLARIZE1", 0.1, "")],
                "R": [("X_ERROR", 2.0, "after")],
                "M": [("X_ERROR", 5.0, "before")],
                "MR": [("X_ERROR", 5.0, "before"), ("X_ERROR", 2.0, "after")],
            }.get(role.get(q), [("DEPOLARIZE1", 0.1, "")])  # idle
            if slow and role.get(q) not in ("M", "MR", "R"):
                expected = expected + [("DEPOLARIZE1", 2.0, "")]  # resonator idle
            assert sorted(got[q]) == sorted(expected), (q, role.get(q), moment)
            checked += 1
    assert checked == len(qubits) * sum(1 for m in moments if any(
        i.name in ("M", "MR", "R", "H", "CX") for i in m))
