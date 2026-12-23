"""Surface-code circuits and syndrome sampling with Stim.

Every experiment in this project is the rotated surface-code memory experiment (Stim's
`surface_code:rotated_memory_z`), with (d**2 - 1) * rounds detectors and one logical
observable. `NOISE_MODELS` names four versions of it, from most to least realistic:

- "si1000-cz-var" (the default, `DEFAULT_NOISE`): SI1000 noise on a CZ-native circuit,
  with qubit-to-qubit variation in the error rates. One fixed, seeded simulated chip.
- "si1000-cz": SI1000 noise on a CZ-native circuit, every qubit alike.
- "si1000": SI1000 noise on Stim's CX-based circuit (Phase 2's first SI1000 results).
- "uniform": every gate, reset, measurement and idle round fails with the same p (Stim's
  four noise knobs all set to p), on the CX circuit. Phase 1 and the docs/PLAN.md §2
  reference table use it; it's kept as a comparison.

**SI1000** is superconducting-inspired noise from Gidney et al., "A Fault-Tolerant
Honeycomb Memory" (2021), Table 1. One parameter p, the two-qubit gate error; the other
rates are fixed multiples of it, in roughly the ratios of real superconducting hardware,
where measurement is the weakest operation:

    two-qubit gate              DEPOLARIZE2(p) after the gate
    single-qubit gate           DEPOLARIZE1(p/10) after the gate
    measurement                 X_ERROR(5p) before it (flips the result)
    reset                       X_ERROR(2p) after it
    idle (not used this layer)  DEPOLARIZE1(p/10)
    not measured or reset in a  DEPOLARIZE1(2p) ("resonator idle": measurement and
      layer that measures or    reset take much longer than gates). Stacks with the
      resets other qubits       idle channel, as in the paper's Table 1.

At p = 0.15%, measurement error is 0.75%, close to Google's Willow chip (two-qubit gate
error about 0.33%, measurement error about 0.77%).

**CZ-native circuits** (`cz_native`): Willow's native two-qubit gate is CZ, so each CX(c, t)
becomes H(t)·CZ(c, t)·H(t). The extra Hadamards carry single-qubit gate noise and add
layers in which other qubits idle.

**Qubit-to-qubit variation** (`Variation`): on a real chip every qubit and gate is a little
different. Each gate pair and qubit gets its own multiplier on its SI1000 rate, drawn once
from spreads reported for Willow. Decoders are built from the circuit's own detector error
model, so PyMatching knows the true per-qubit rates, like a perfectly calibrated decoder.
"""

import hashlib
import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import stim

NOISE_MODELS = ("si1000-cz-var", "si1000-cz", "si1000", "uniform")
DEFAULT_NOISE = "si1000-cz-var"
NOISE_LABELS = {
    "si1000-cz-var": "SI1000 noise, CZ gates, qubit variation",
    "si1000-cz": "SI1000 noise, CZ gates",
    "si1000": "SI1000 noise, CX gates",
    "uniform": "uniform noise",
}

_ANNOTATIONS = {"DETECTOR", "OBSERVABLE_INCLUDE", "QUBIT_COORDS", "SHIFT_COORDS"}


@dataclass(frozen=True)
class Variation:
    """Qubit-to-qubit spread of the SI1000 error rates: one fixed, seeded simulated chip.

    Every gate pair and every qubit gets its own multiplier on its SI1000 rate, drawn once
    from a log-normal distribution with mean 1 (so rates stay positive and average to the
    nominal ones). The spreads are coefficients of variation (standard deviation ÷ mean),
    read off Google's Willow spec sheet for its error-correction chip, assuming its "±" is
    the spread across qubits:

        two-qubit gates   0.55  CZ error 0.33% ± 0.18%
        measurement       0.27  0.77% ± 0.21%; also used for reset, independently drawn
        coherence         0.19  T1 68 ± 13 µs; one multiplier per qubit for its idle,
                                single-qubit gate and resonator-idle noise

    The multipliers depend only on the seed and the qubit indices, so the same chip is used
    for every p (all of a qubit's rates scale with p together).
    """

    seed: int = 2026
    two_qubit_cv: float = 0.55
    measure_cv: float = 0.27
    coherence_cv: float = 0.19

    @lru_cache(maxsize=None)
    def factor(self, kind: str, *qubits: int) -> float:
        """The multiplier for one gate pair or qubit. kind: two_qubit, measure, reset, coherence."""
        cv = {"two_qubit": self.two_qubit_cv, "measure": self.measure_cv,
              "reset": self.measure_cv, "coherence": self.coherence_cv}[kind]
        key = f"qecdec-variation|{self.seed}|{kind}|{','.join(map(str, sorted(qubits)))}"
        rng = np.random.default_rng(int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "little"))
        sigma = math.sqrt(math.log1p(cv * cv))
        return math.exp(sigma * rng.standard_normal() - sigma * sigma / 2)


DEVICE = Variation()  # the simulated chip behind "si1000-cz-var"


def make_circuit(d: int, rounds: int, p: float, noise: str = DEFAULT_NOISE) -> stim.Circuit:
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
    base = stim.Circuit.generated("surface_code:rotated_memory_z", distance=d, rounds=rounds)
    if noise == "si1000":
        return si1000(base, p)
    if noise == "si1000-cz":
        return si1000(cz_native(base), p)
    if noise == "si1000-cz-var":
        return si1000(cz_native(base), p, variation=DEVICE)
    raise ValueError(f"unknown noise model {noise!r}; expected one of {NOISE_MODELS}")


def _moments(circuit: stim.Circuit) -> list[list[stim.CircuitInstruction]]:
    """A flat circuit's instructions, split at TICKs."""
    moments, current = [], []
    for inst in circuit:
        if inst.name == "TICK":
            moments.append(current)
            current = []
        else:
            current.append(inst)
    moments.append(current)
    return moments


def cz_native(circuit: stim.Circuit) -> stim.Circuit:
    """The same circuit with CZ as its only two-qubit gate, as on CZ-native chips.

    Each CX(c, t) becomes H(t)·CZ(c, t)·H(t). Hadamards, including the circuit's own, are
    deferred until their qubit is next used: two on a qubit that sits idle in between cancel,
    and the rest are gathered into one layer just before the gate or measurement that needs
    them. Measurements, detectors and the observable are unchanged; `tests/test_sim.py`
    checks that the two circuits have exactly the same stabilizer flows.
    """
    out = stim.Circuit()
    pending: set[int] = set()  # qubits owing a Hadamard
    carried: list[stim.CircuitInstruction] = []  # annotations from a moment that vanished
    first = True

    def emit(instructions: list[stim.CircuitInstruction]) -> None:
        nonlocal first, carried
        if not first:
            out.append("TICK")
        first = False
        for inst in carried + instructions:
            out.append(inst)
        carried = []

    def settle(qubits) -> None:
        """Apply the Hadamards owed by these qubits, in a layer of their own."""
        owed = sorted(pending.intersection(qubits))
        if owed:
            emit([stim.CircuitInstruction("H", [stim.GateTarget(q) for q in owed])])
            pending.difference_update(owed)

    for moment in _moments(circuit.flattened()):
        ops = [i for i in moment if i.name not in _ANNOTATIONS]
        notes = [i for i in moment if i.name in _ANNOTATIONS]
        if ops and all(i.name == "H" for i in ops):
            for inst in ops:
                pending.symmetric_difference_update(t.value for t in inst.targets_copy())
            carried += notes
        elif any(i.name == "CX" for i in ops):
            if not all(i.name == "CX" for i in ops):
                raise ValueError("a moment mixes CX with other gates")
            pairs = [t.value for inst in ops for t in inst.targets_copy()]
            targets = pairs[1::2]
            pending.symmetric_difference_update(targets)  # the H before each CZ
            settle(pairs)  # a pending H can't pass through a CZ on its qubit
            emit([stim.CircuitInstruction("CZ", [stim.GateTarget(q) for q in pairs])] + notes)
            pending.symmetric_difference_update(targets)  # the H after each CZ
        elif ops:
            settle({t.value for inst in ops for t in inst.targets_copy()})
            emit(moment)
        else:
            carried += notes
    settle(set(pending))
    if carried:
        emit([])
    return out


def si1000(circuit: stim.Circuit, p: float, variation: Variation | None = None) -> stim.Circuit:
    """Adds SI1000 noise of strength p to a noiseless circuit (see the module docstring).

    Works moment by moment (a moment is everything between two TICKs) on the flattened
    circuit, so loops are unrolled and each qubit's role in every moment is explicit. Only
    Z-basis measurements and resets (M, MR, R) are supported, which is all the memory-Z
    experiment uses. With `variation`, each gate pair's and qubit's rate is scaled by its
    own multiplier.
    """
    if not 0 <= p <= 0.1:
        raise ValueError(f"p = {p} is outside SI1000's sensible range (measurement error is 5p)")
    flat = circuit.flattened()
    qubits = sorted({t.value for inst in flat if inst.name not in _ANNOTATIONS | {"TICK"}
                     for t in inst.targets_copy() if t.is_qubit_target})
    out = stim.Circuit()

    def noise(name: str, targets: list[int], rate: float, kind: str) -> None:
        if variation is None:
            out.append(name, targets, rate)
            return
        arity = 2 if name == "DEPOLARIZE2" else 1
        for i in range(0, len(targets), arity):
            group = targets[i:i + arity]
            out.append(name, group, min(0.5, rate * variation.factor(kind, *group)))

    def flush(moment: list[stim.CircuitInstruction]) -> None:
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
                noise("X_ERROR", targets, 5 * p, "measure")
                out.append(inst)
                if inst.name == "MR":
                    noise("X_ERROR", targets, 2 * p, "reset")
            elif inst.name == "R":
                measured_or_reset.update(targets)
                out.append(inst)
                noise("X_ERROR", targets, 2 * p, "reset")
            elif gate.is_unitary and gate.is_two_qubit_gate:
                out.append(inst)
                noise("DEPOLARIZE2", targets, p, "two_qubit")
            elif gate.is_unitary and gate.is_single_qubit_gate:
                out.append(inst)
                noise("DEPOLARIZE1", targets, p / 10, "coherence")
            else:
                raise ValueError(f"SI1000 here doesn't support {inst.name}")
        if touched:  # a moment with only annotations has no duration
            idle = [q for q in qubits if q not in touched]
            if idle:
                noise("DEPOLARIZE1", idle, p / 10, "coherence")
            if measured_or_reset:
                waiting = [q for q in qubits if q not in measured_or_reset]
                if waiting:
                    noise("DEPOLARIZE1", waiting, 2 * p, "coherence")

    moments = _moments(flat)
    for i, moment in enumerate(moments):
        if i:
            out.append("TICK")
        flush(moment)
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
