from functools import partial

import numpy as np
import pytest

from qecdec.baselines import (
    CorrelatedMatchingDecoder,
    LookupTableDecoder,
    PyMatchingDecoder,
    syndrome_index,
)
from qecdec.evaluate import (
    decode_shots,
    evaluate,
    paired_z,
    shots_for_failures,
    two_proportion_z,
)
from qecdec.reference import REFERENCE_FAILURES, REFERENCE_SHOTS
from qecdec.sim import NOISE_MODELS, detector_error_model, make_circuit, sample

Z_MAX = 4.0  # |z| above this is a real mismatch, not noise (false alarm ~6e-5 per check)


@pytest.mark.parametrize("noise", NOISE_MODELS)
@pytest.mark.parametrize("d", [3, 5])
@pytest.mark.parametrize("decoder_cls", [PyMatchingDecoder, CorrelatedMatchingDecoder])
def test_all_zero_syndrome_predicts_no_flip(d, decoder_cls, noise):
    circuit = make_circuit(d, d, 0.005, noise)
    decoder = decoder_cls(detector_error_model(circuit))
    pred = decoder.decode_batch(np.zeros((4, circuit.num_detectors), dtype=bool))
    assert pred.shape == (4,) and pred.dtype == np.bool_
    assert not pred.any()


REFERENCE_POINTS = [(noise, d, p) for noise in NOISE_MODELS
                    for d, p in sorted(REFERENCE_FAILURES[noise])]


@pytest.mark.parametrize("noise, d, p", REFERENCE_POINTS)
def test_pymatching_ler_matches_reference(noise, d, p):
    # The reference counts came from an arm64 Mac; CI runs on x86 Linux, where the same
    # seed gives different shots. So compare within error bars: about 1000 expected
    # failures per point, capped at 10^6 shots to keep the run short.
    ref = REFERENCE_FAILURES[noise][d, p]
    ref_ler = ref / REFERENCE_SHOTS
    shots = min(1_000_000, max(20_000, shots_for_failures(ref_ler, failures=1000)))
    result = evaluate({"pymatching": PyMatchingDecoder}, d, d, p, shots, seed=2026,
                      noise=noise)["pymatching"]
    z = two_proportion_z(result.failures, result.shots, ref, REFERENCE_SHOTS)
    assert abs(z) < Z_MAX, f"LER {result.ler:.3e} vs reference {ref_ler:.3e}, z = {z:.1f}"


@pytest.mark.parametrize("noise, below, above", [
    ("uniform", 0.005, 0.01),  # the curves cross between 0.5% and 1% (Phase 1 exit)
    ("si1000", 0.003, 0.007),  # SI1000 surface-code threshold: 0.3-0.5% (Gidney et al.)
    ("si1000-cz", 0.003, 0.007),
    ("si1000-cz-var", 0.003, 0.007),
])
def test_threshold_crossing(noise, below, above):
    # Below threshold the larger code is better; above it, worse.
    def ler(d, p, shots):
        return evaluate({"pymatching": PyMatchingDecoder}, d, d, p, shots, seed=11,
                        noise=noise)["pymatching"]

    for p, shots, d5_better in [(below, 200_000, True), (above, 50_000, False)]:
        d3, d5 = ler(3, p, shots), ler(5, p, shots)
        z = two_proportion_z(d3.failures, d3.shots, d5.failures, d5.shots)
        assert (z > Z_MAX) if d5_better else (z < -Z_MAX), (
            f"p={p}: d=3 LER {d3.ler:.3e}, d=5 LER {d5.ler:.3e}, z = {z:.1f}")


def test_correlated_matching_beats_plain_at_d5():
    # docs/PLAN.md §2 (uniform noise): correlated matching is 21% better at d=5, p=0.5%
    # (paired z = 14 on 212k shots). On 50k shots, expect a paired z of about 7.
    circuit = make_circuit(5, 5, 0.005, "uniform")
    dets, obs = sample(circuit, 50_000, seed=12)
    _, failed = decode_shots({"plain": PyMatchingDecoder, "corr": CorrelatedMatchingDecoder},
                             detector_error_model(circuit), dets, obs, d=5, rounds=5, p=0.005)
    z = paired_z(failed["plain"], failed["corr"])
    assert z > Z_MAX, f"correlated vs plain matching at d=5: paired z = {z:.1f}"


def test_syndrome_index():
    dets = np.zeros((3, 24), dtype=bool)
    dets[1, 0] = True
    dets[2, [1, 8, 23]] = True
    assert syndrome_index(dets).tolist() == [0, 1, (1 << 1) | (1 << 8) | (1 << 23)]
    with pytest.raises(ValueError):
        syndrome_index(np.zeros((1, 33), dtype=bool))


def test_lookup_table_is_the_majority_vote_of_its_training_shots():
    # One round at d=3 has 8 detectors, so the whole table (256 entries) can be checked
    # against a direct count of the same training shots. Stim's stream depends on how many
    # shots each call asks for, so draw them the way the table does: 3 chunks of 2**16.
    circuit = make_circuit(3, 1, 0.02, "uniform")
    dem = detector_error_model(circuit)
    lut = LookupTableDecoder(dem, train_shots=3 * 2**16, seed=5, chunk=2**16, min_count=3)
    sampler = dem.compile_sampler(seed=5)
    chunks = [sampler.sample(2**16) for _ in range(3)]
    dets = np.concatenate([c[0] for c in chunks])
    obs = np.concatenate([c[1] for c in chunks])
    index = syndrome_index(dets)
    flips = np.bincount(index, weights=obs[:, 0], minlength=256)
    seen = np.bincount(index, minlength=256)
    assert np.array_equal(lut.flip, flips > seen - flips)
    assert np.array_equal(lut.known, seen >= 3)
    assert not lut.flip[0]  # no detection events: no flip

    # Known inputs come from the table, unknown ones from PyMatching.
    test_dets, _ = sample(circuit, 20_000, seed=6)
    pred = lut.decode_batch(test_dets)
    test_index = syndrome_index(test_dets)
    known = lut.known[test_index]
    assert np.array_equal(pred[known], lut.flip[test_index[known]])
    pm = PyMatchingDecoder(dem).decode_batch(test_dets)
    assert np.array_equal(pred[~known], pm[~known])
    assert lut.coverage(test_dets) == pytest.approx(known.mean())


def test_lookup_table_cache(tmp_path):
    dem = detector_error_model(make_circuit(3, 1, 0.02, "uniform"))
    built = LookupTableDecoder(dem, train_shots=50_000, cache_dir=tmp_path)
    assert len(list(tmp_path.glob("lut-8det-*.npz"))) == 1
    loaded = LookupTableDecoder(dem, train_shots=50_000, cache_dir=tmp_path)
    assert np.array_equal(built.flip, loaded.flip) and np.array_equal(built.known, loaded.known)
    LookupTableDecoder(dem, train_shots=60_000, cache_dir=tmp_path)  # new settings, new file
    assert len(list(tmp_path.glob("lut-8det-*.npz"))) == 2


def test_lookup_table_beats_pymatching_at_d3():
    # docs/PLAN.md §2 (uniform noise). Even a table from only 10^7 shots is about 10%
    # better than PyMatching at p = 0.5% (paired z about 8 on 200k test shots).
    circuit = make_circuit(3, 3, 0.005, "uniform")
    dets, obs = sample(circuit, 200_000, seed=13)
    factory = partial(LookupTableDecoder, train_shots=10_000_000)
    _, failed = decode_shots({"pm": PyMatchingDecoder, "lut": factory},
                             detector_error_model(circuit), dets, obs, d=3, rounds=3, p=0.005)
    z = paired_z(failed["pm"], failed["lut"])
    assert z > Z_MAX, f"lookup table vs PyMatching at d=3: paired z = {z:.1f}"


def test_lookup_table_refuses_large_codes():
    with pytest.raises(ValueError):
        LookupTableDecoder(detector_error_model(make_circuit(5, 5, 0.005)))
