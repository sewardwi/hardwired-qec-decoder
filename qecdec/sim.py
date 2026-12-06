"""Surface-code circuits and syndrome sampling with Stim.

Every experiment in this project is Stim's rotated surface-code memory experiment
(`surface_code:rotated_memory_z`) under circuit-level depolarizing noise, with all four of
Stim's noise knobs set to the same physical error rate p. The circuit has
(d**2 - 1) * rounds detectors and one logical observable.
"""

import numpy as np
import stim


def make_circuit(d: int, rounds: int, p: float) -> stim.Circuit:
    """Rotated memory-Z surface code of distance d, `rounds` rounds, noise strength p."""
    return stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=d,
        rounds=rounds,
        after_clifford_depolarization=p,
        after_reset_flip_probability=p,
        before_measure_flip_probability=p,
        before_round_data_depolarization=p,
    )


def detector_error_model(circuit: stim.Circuit) -> stim.DetectorErrorModel:
    """The circuit's detector error model (DEM), built the same way Sinter builds it.

    Decoders are compiled from this, on both evaluation paths (`qecdec.evaluate`), so the
    seeded path and Sinter sweeps decode with an identical model. `decompose_errors=True`
    splits each error into graphlike pieces, which matching decoders need.
    """
    return circuit.detector_error_model(decompose_errors=True, approximate_disjoint_errors=True)


def sample(circuit: stim.Circuit, shots: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Sample `shots` runs of the circuit.

    Returns:
        dets: bool array, shape [shots, num_detectors]. The detection events, i.e. the
            decoder's input.
        obs: bool array, shape [shots]. Whether the logical observable flipped, i.e. the
            label a decoder has to predict.

    A fixed seed reproduces the same samples only with the same Stim version on the same
    CPU architecture; Stim doesn't promise more. Compare results across machines (for
    example, the arm64 Mac vs. x86 CI) within error bars, not exactly.
    """
    if circuit.num_observables != 1:
        raise ValueError(f"expected 1 logical observable, got {circuit.num_observables}")
    sampler = circuit.compile_detector_sampler(seed=seed)
    dets, obs = sampler.sample(shots, separate_observables=True)
    return dets, obs[:, 0]
