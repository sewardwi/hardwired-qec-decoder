import collections

import numpy as np
import pytest
import stim

from qecdec.evaluate import two_proportion_z
from qecdec.reference import REFERENCE_SHOTS, REFERENCE_TRIVIAL
from qecdec.sim import (
    DEVICE,
    NOISE_MODELS,
    Variation,
    cz_native,
    detector_error_model,
    make_circuit,
    sample,
    si1000,
)

NOISE_CHANNELS = ("DEPOLARIZE1", "DEPOLARIZE2", "X_ERROR")


def generated(d: int, rounds: int) -> stim.Circuit:
    return stim.Circuit.generated("surface_code:rotated_memory_z", distance=d,
                                  rounds=rounds).flattened()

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
    base = generated(3, 3)
    assert make_circuit(3, 3, 0.002, "si1000").without_noise() == base
    assert make_circuit(3, 3, 0.002, "si1000-cz").without_noise() == cz_native(base)
    assert make_circuit(3, 3, 0.002, "si1000-cz-var").without_noise() == cz_native(base)


@pytest.mark.parametrize("gates", ["cx", "cz"])
@pytest.mark.parametrize("d, rounds", [(3, 3), (5, 2)])
def test_si1000_noise_on_every_qubit_in_every_moment(d, rounds, gates):
    # Re-derive the rules of Gidney et al. (2021), Table 1, moment by moment, and check that
    # each qubit gets exactly the noise its role calls for, and nothing else.
    p = 0.002
    base = generated(d, rounds) if gates == "cx" else cz_native(generated(d, rounds))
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
            elif inst.name in ("M", "MR", "R", "H", "CX", "CZ"):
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
                "CZ": [("DEPOLARIZE2", 1.0, "")],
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
        i.name in ("M", "MR", "R", "H", "CX", "CZ") for i in m))


# --- CZ-native circuits ---------------------------------------------------------------


@pytest.mark.parametrize("d, rounds", [(3, 3), (5, 2)])
def test_cz_native_is_exactly_equivalent(d, rounds):
    base = generated(d, rounds)
    cz = cz_native(base)
    names = {inst.name for inst in cz}
    assert "CZ" in names and not names & {"CX", "CNOT"}
    assert cz.num_measurements == base.num_measurements
    assert cz.num_detectors == base.num_detectors and cz.num_observables == 1
    # Same stabilizer flows, measurement record by measurement record: the two circuits do
    # exactly the same thing.
    assert cz.has_all_flows(base.flow_generators())
    assert base.has_all_flows(cz.flow_generators())


def test_cz_native_flow_check_catches_a_missing_hadamard():
    base = generated(3, 3)
    cz = cz_native(base)
    broken = stim.Circuit()
    dropped = False
    for inst in cz:
        if inst.name == "H" and not dropped:
            dropped = True
            continue
        broken.append(inst)
    assert dropped and not broken.has_all_flows(base.flow_generators())


def test_cz_native_moments_hold_one_kind_of_gate():
    # SI1000 assigns idle noise moment by moment, so gates and measurements mustn't mix.
    for moment in str(cz_native(generated(3, 3))).split("TICK"):
        names = {line.split()[0].split("(")[0] for line in moment.strip().splitlines()}
        gates = names - {"DETECTOR", "OBSERVABLE_INCLUDE", "QUBIT_COORDS", "SHIFT_COORDS"}
        assert len(gates) <= 1 or gates <= {"M", "MR"}, gates


# --- Qubit-to-qubit variation -----------------------------------------------------------


def test_variation_multipliers():
    two_qubit = np.array([DEVICE.factor("two_qubit", q, q + 1) for q in range(20_000)])
    assert two_qubit.mean() == pytest.approx(1.0, abs=0.02)
    assert two_qubit.std() / two_qubit.mean() == pytest.approx(0.55, abs=0.03)
    coherence = np.array([DEVICE.factor("coherence", q) for q in range(20_000)])
    assert coherence.std() / coherence.mean() == pytest.approx(0.19, abs=0.01)
    assert DEVICE.factor("measure", 7) == Variation().factor("measure", 7)  # a fixed chip
    assert DEVICE.factor("two_qubit", 3, 5) == DEVICE.factor("two_qubit", 5, 3)  # a pair
    assert DEVICE.factor("measure", 7) != DEVICE.factor("reset", 7)  # independent draws
    assert Variation(seed=1).factor("measure", 7) != DEVICE.factor("measure", 7)


def test_si1000_variation_scales_each_rate_by_its_multiplier():
    p = 0.002
    base = cz_native(generated(3, 2))
    nominal, varied = si1000(base, p), si1000(base, p, variation=DEVICE)
    assert varied.without_noise() == nominal.without_noise() == base

    def rates(circuit):
        # (moment, channel, qubits, before/after a measurement of them) -> rates
        out, moment, measured = collections.defaultdict(list), 0, set()
        for inst in circuit:
            targets = [t.value for t in inst.targets_copy()]
            if inst.name == "TICK":
                moment, measured = moment + 1, set()
            elif inst.name in ("M", "MR"):
                measured.update(targets)
            elif inst.name in NOISE_CHANNELS:
                arity = 2 if inst.name == "DEPOLARIZE2" else 1
                for i in range(0, len(targets), arity):
                    group = tuple(targets[i:i + arity])
                    when = "after" if set(group) & measured else "before"
                    out[moment, inst.name, group, when].append(inst.gate_args_copy()[0])
        return out

    kind = {("DEPOLARIZE2", 1.0): "two_qubit", ("X_ERROR", 5.0): "measure",
            ("X_ERROR", 2.0): "reset", ("DEPOLARIZE1", 0.1): "coherence",
            ("DEPOLARIZE1", 2.0): "coherence"}
    by_nominal, by_varied = rates(nominal), rates(varied)
    assert by_nominal.keys() == by_varied.keys()
    for key, nominal_rates in by_nominal.items():
        _, name, group, _ = key
        # Only idle + resonator idle stack on one key, and they share the coherence factor.
        for r0, r1 in zip(sorted(nominal_rates), sorted(by_varied[key])):
            factor = DEVICE.factor(kind[name, round(r0 / p, 6)], *group)
            assert r1 == pytest.approx(min(0.5, r0 * factor))
