"""Surface-code circuits and syndrome sampling with Stim.

Every experiment in this project is Stim's rotated surface-code memory experiment
(`surface_code:rotated_memory_z`), with (d**2 - 1) * rounds detectors and one logical
observable, under one of two circuit-level noise models (`NOISE_MODELS`):

- "si1000" (the default): superconducting-inspired noise from Gidney et al., "A
  Fault-Tolerant Honeycomb Memory" (2021). One parameter p, the two-qubit gate error; the
  other error rates are fixed multiples of it, in roughly the ratios of real
  superconducting hardware, where measurement is the weakest operation:

      two-qubit gate              DEPOLARIZE2(p) after the gate
      single-qubit gate           DEPOLARIZE1(p/10) after the gate
      measurement                 X_ERROR(5p) before it (flips the result)
      reset                       X_ERROR(2p) after it
      idle (not used this layer)  DEPOLARIZE1(p/10)
      not measured or reset in a  DEPOLARIZE1(2p) ("resonator idle": measurement and
        layer that measures or    reset take much longer than gates). Stacks with the
        resets other qubits       idle channel, as in the paper's Table 1.

  At p = 0.15%, measurement error is 0.75%, which is close to Google's Willow chip (two-qubit
  gate error about 0.33%, measurement error about 0.77%). Stim's circuit uses CX as its
  two-qubit gate; here CX is treated as native. On CZ-native hardware each CX would also
  need two Hadamards, whose p/10 noise isn't modeled.
- "uniform": every gate, reset, measurement and idle round gets the same error rate p
  (Stim's four noise knobs all set to p). Phase 1 and the docs/PLAN.md §2 reference table
  use it. Real hardware isn't uniform, so it's kept as a comparison.
"""

import numpy as np
import stim

NOISE_MODELS = ("si1000", "uniform")

_ANNOTATIONS = {"DETECTOR", "OBSERVABLE_INCLUDE", "QUBIT_COORDS", "SHIFT_COORDS"}


def make_circuit(d: int, rounds: int, p: float, noise: str = "si1000") -> stim.Circuit:
    """Rotated memory-Z surface code of distance d, `rounds` rounds, noise strength p."""
    if noise == "uniform":
        return stim.Circuit.generated(
            "surface_code:rotated_memory_z",
            distance=d,
            rounds=rounds,
            after_clifford_depolarization=p,
            after_reset_flip_probability=p,
            before_measure_flip_probability=p,
            before_round_data_depolarization=p,
        )
    if noise == "si1000":
        return si1000(stim.Circuit.generated("surface_code:rotated_memory_z", distance=d,
                                             rounds=rounds), p)
    raise ValueError(f"unknown noise model {noise!r}; expected one of {NOISE_MODELS}")


def si1000(circuit: stim.Circuit, p: float) -> stim.Circuit:
    """Adds SI1000 noise of strength p to a noiseless circuit (see the module docstring).

    Works moment by moment (a moment is everything between two TICKs) on the flattened
    circuit, so loops are unrolled and each qubit's role in every moment is explicit. Only
    Z-basis measurements and resets (M, MR, R) are supported, which is all the memory-Z
    experiment uses.
    """
    if not 0 <= p <= 0.1:
        raise ValueError(f"p = {p} is outside SI1000's sensible range (measurement error is 5p)")
    flat = circuit.flattened()
    qubits = sorted({t.value for inst in flat if inst.name not in _ANNOTATIONS | {"TICK"}
                     for t in inst.targets_copy() if t.is_qubit_target})
    out = stim.Circuit()
    moment: list[stim.CircuitInstruction] = []

    def flush() -> None:
        touched: set[int] = set()
        measured_or_reset: set[int] = set()
        for inst in moment:
            if inst.name in _ANNOTATIONS:
                out.append(inst)
                continue
            if inst.gate_args_copy():
                raise ValueError(f"expected a noiseless circuit, got {inst}")
            targets = [t.value for t in inst.targets_copy()]
            if not all(t.is_qubit_target for t in inst.targets_copy()):
                raise ValueError(f"unsupported targets in {inst}")
            touched.update(targets)
            gate = stim.gate_data(inst.name)
            if inst.name in ("M", "MR"):
                measured_or_reset.update(targets)
                out.append("X_ERROR", targets, 5 * p)
                out.append(inst)
                if inst.name == "MR":
                    out.append("X_ERROR", targets, 2 * p)
            elif inst.name == "R":
                measured_or_reset.update(targets)
                out.append(inst)
                out.append("X_ERROR", targets, 2 * p)
            elif gate.is_unitary and gate.is_two_qubit_gate:
                out.append(inst)
                out.append("DEPOLARIZE2", targets, p)
            elif gate.is_unitary and gate.is_single_qubit_gate:
                out.append(inst)
                out.append("DEPOLARIZE1", targets, p / 10)
            else:
                raise ValueError(f"SI1000 here doesn't support {inst.name}")
        if touched:  # a moment with only annotations has no duration
            idle = [q for q in qubits if q not in touched]
            if idle:
                out.append("DEPOLARIZE1", idle, p / 10)
            if measured_or_reset:
                waiting = [q for q in qubits if q not in measured_or_reset]
                if waiting:
                    out.append("DEPOLARIZE1", waiting, 2 * p)
        moment.clear()

    for inst in flat:
        if inst.name == "TICK":
            flush()
            out.append("TICK")
        else:
            moment.append(inst)
    flush()
    return out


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
