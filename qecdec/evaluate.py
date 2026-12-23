"""Logical error rates (LERs), error bars, and the two evaluation paths.

Both paths take decoders as `qecdec.baselines.DecoderFactory`s and return `LerResult`s:

- `evaluate()` is seeded and runs in one process. It samples one set of shots and decodes
  it with every decoder given, so decoders are compared on identical shots. Tests use it.
  `decode_shots()` does the same on shots you supply (Phase 2's fixed test sets, from
  `qecdec.data`) and also returns which shots each decoder got wrong, for `paired_z`.
- `sweep()` runs Sinter, in parallel across processes, for LER-vs-p curves. Sinter takes
  no seed, so sweeps reproduce within error bars, not exactly. Decoders reach Sinter
  through `SinterDecoder`, so the NN will go through the same path as PyMatching.
"""

import math
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import numpy as np
import sinter
import stim

from qecdec.baselines import Decoder, DecoderFactory
from qecdec.sim import DEFAULT_NOISE, detector_error_model, make_circuit, sample

Z_95 = 1.959963984540054  # two-sided 95% normal quantile


def wilson_interval(failures: int, shots: int, z: float = Z_95) -> tuple[float, float]:
    """Wilson score interval for a binomial failure rate (95% by default).

    Unlike the normal approximation, it stays inside [0, 1] and behaves sensibly when
    there are few or zero failures.
    """
    if shots <= 0:
        raise ValueError("shots must be positive")
    if not 0 <= failures <= shots:
        raise ValueError("failures must be between 0 and shots")
    phat = failures / shots
    z2 = z * z
    denom = 1 + z2 / shots
    center = (phat + z2 / (2 * shots)) / denom
    half = z * math.sqrt(phat * (1 - phat) / shots + z2 / (4 * shots * shots)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def ler_per_round(ler_shot, rounds: int):
    """Per-round LER from per-shot LER: ε = (1 − (1 − 2·P_L)^(1/r)) / 2.

    This inverts P_L = (1 − (1 − 2ε)^r) / 2, which models the logical observable as
    flipping independently with probability ε in each of the r rounds. P_L at or above
    0.5 (no information left) maps to 0.5. Accepts scalars or arrays.
    """
    base = np.clip(1 - 2 * np.asarray(ler_shot, dtype=float), 0.0, 1.0)
    return (1 - base ** (1 / rounds)) / 2


def shots_for_failures(ler: float, failures: int = 100) -> int:
    """Shots needed to expect `failures` logical failures at error rate `ler`.

    The plan's budget is about 100 or more failures per data point, which puts the
    relative error bar at about ±20% (95%) or better.
    """
    return math.ceil(failures / ler)


def two_proportion_z(failures_a: int, shots_a: int, failures_b: int, shots_b: int) -> float:
    """z-score of the difference between two failure rates, each with binomial error.

    |z| below about 3–4 means the two are consistent. Used to compare LERs across runs
    and machines, which can't be compared exactly (see `qecdec.sim.sample`).
    """
    pa, pb = failures_a / shots_a, failures_b / shots_b
    var = pa * (1 - pa) / shots_a + pb * (1 - pb) / shots_b
    return 0.0 if var == 0 else (pa - pb) / math.sqrt(var)


def paired_z(failed_a: np.ndarray, failed_b: np.ndarray) -> float:
    """z-score comparing two decoders scored on the same shots (McNemar's test).

    `failed_a` and `failed_b` mark the shots each decoder got wrong. Only shots where
    exactly one decoder fails carry information, so the noise both decoders share cancels,
    which makes this far more sensitive than `two_proportion_z`. Positive when decoder b
    fails less often than decoder a, that is, when b is better.
    """
    a_only = int(np.count_nonzero(failed_a & ~failed_b))
    b_only = int(np.count_nonzero(failed_b & ~failed_a))
    n = a_only + b_only
    return 0.0 if n == 0 else (a_only - b_only) / math.sqrt(n)


def crossing_point(ps, ler_a, ler_b) -> float | None:
    """Physical error rate where two LER-vs-p curves cross, or None if they don't.

    `ps` must be increasing. Interpolates linearly in log-log space between the first
    pair of neighboring points where the curves swap order. For two code distances, the
    crossing estimates the threshold.
    """
    ps = np.asarray(ps, dtype=float)
    diff = np.log(np.asarray(ler_b, dtype=float)) - np.log(np.asarray(ler_a, dtype=float))
    for i in range(len(ps)):
        if diff[i] == 0:
            return float(ps[i])
        if i + 1 < len(ps) and diff[i] * diff[i + 1] < 0:
            t = diff[i] / (diff[i] - diff[i + 1])
            log_p = np.log(ps[i]) + t * (np.log(ps[i + 1]) - np.log(ps[i]))
            return float(np.exp(log_p))
    return None


@dataclass(frozen=True)
class LerResult:
    """One decoder's logical failures on one experiment (d, rounds, p)."""

    decoder: str
    d: int
    rounds: int
    p: float
    shots: int
    failures: int
    seconds: float  # evaluate(): decoding wall time. sweep(): Sinter's total worker time.

    @property
    def ler(self) -> float:
        """LER per shot: the fraction of shots where the decoder got the observable wrong."""
        return self.failures / self.shots

    @property
    def ci(self) -> tuple[float, float]:
        """95% Wilson interval on `ler`."""
        return wilson_interval(self.failures, self.shots)

    @property
    def ler_per_round(self) -> float:
        return float(ler_per_round(self.ler, self.rounds))

    @property
    def ci_per_round(self) -> tuple[float, float]:
        lo, hi = self.ci
        return float(ler_per_round(lo, self.rounds)), float(ler_per_round(hi, self.rounds))

    def row(self) -> dict:
        """Flat dict for CSV output."""
        lo, hi = self.ci
        rlo, rhi = self.ci_per_round
        return {
            "decoder": self.decoder, "d": self.d, "rounds": self.rounds, "p": self.p,
            "shots": self.shots, "failures": self.failures,
            "ler": self.ler, "ler_lo": lo, "ler_hi": hi,
            "ler_per_round": self.ler_per_round, "ler_per_round_lo": rlo,
            "ler_per_round_hi": rhi,
            "seconds": self.seconds,
        }


def evaluate(
    decoders: Mapping[str, DecoderFactory], d: int, rounds: int, p: float, shots: int, seed: int,
    noise: str = DEFAULT_NOISE,
) -> dict[str, LerResult]:
    """Decode the same seeded shots with each decoder. Returns {decoder name: result}."""
    circuit = make_circuit(d, rounds, p, noise)
    dets, obs = sample(circuit, shots, seed)
    results, _ = decode_shots(decoders, detector_error_model(circuit), dets, obs,
                              d=d, rounds=rounds, p=p)
    return results


def decode_shots(
    decoders: Mapping[str, DecoderFactory | Decoder],
    dem: stim.DetectorErrorModel,
    dets: np.ndarray,
    obs: np.ndarray,
    *,
    d: int,
    rounds: int,
    p: float,
) -> tuple[dict[str, LerResult], dict[str, np.ndarray]]:
    """Decode the given shots with each decoder.

    Each value in `decoders` is either a factory, which is built from `dem` here, or an
    already-built decoder (anything with `decode_batch`), so an expensive decoder can be
    reused. Returns ({name: result}, {name: bool mask of the shots it got wrong}); pass two
    masks to `paired_z` to compare two decoders on these shots.
    """
    results, failed = {}, {}
    for name, decoder in decoders.items():
        if isinstance(decoder, type) or not hasattr(decoder, "decode_batch"):
            decoder = decoder(dem)  # a factory (decoder classes are factories too)
        start = time.perf_counter()
        pred = np.asarray(decoder.decode_batch(dets), dtype=bool)
        seconds = time.perf_counter() - start
        if pred.shape != obs.shape:
            raise ValueError(f"{name}: predictions have shape {pred.shape}, expected {obs.shape}")
        failed[name] = pred != obs
        failures = int(np.count_nonzero(failed[name]))
        results[name] = LerResult(name, d, rounds, p, len(obs), failures, seconds)
    return results, failed


class SinterDecoder(sinter.Decoder):
    """Adapts a project `DecoderFactory` to Sinter's custom-decoder interface."""

    def __init__(self, factory: DecoderFactory):
        self.factory = factory

    def compile_decoder_for_dem(self, *, dem: stim.DetectorErrorModel) -> sinter.CompiledDecoder:
        return _CompiledSinterDecoder(self.factory(dem), dem.num_detectors)


class _CompiledSinterDecoder(sinter.CompiledDecoder):
    def __init__(self, decoder: Decoder, num_detectors: int):
        self.decoder = decoder
        self.num_detectors = num_detectors

    def decode_shots_bit_packed(self, *, bit_packed_detection_event_data: np.ndarray) -> np.ndarray:
        # Sinter packs bits little-endian: detector k is bit (k % 8) of byte k // 8.
        dets = np.unpackbits(
            bit_packed_detection_event_data, axis=1, count=self.num_detectors, bitorder="little"
        ).astype(bool)
        pred = np.asarray(self.decoder.decode_batch(dets), dtype=bool)
        return np.packbits(pred[:, None], axis=1, bitorder="little")


def sweep(
    decoders: Mapping[str, DecoderFactory],
    ds: Iterable[int],
    ps: Iterable[float],
    *,
    max_shots: int,
    max_errors: int,
    num_workers: int,
    rounds: int | None = None,
    noise: str = DEFAULT_NOISE,
    print_progress: bool = False,
) -> list[LerResult]:
    """LER for every decoder × distance × p, collected in parallel with Sinter.

    Each point stops at `max_errors` failures or `max_shots` shots, whichever comes
    first. `rounds` defaults to d. Results are sorted by (decoder, d, rounds, p).
    """
    ps = list(ps)
    tasks = []
    for d in ds:
        r = d if rounds is None else rounds
        for p in ps:
            circuit = make_circuit(d, r, p, noise)
            tasks.append(sinter.Task(
                circuit=circuit,
                detector_error_model=detector_error_model(circuit),
                json_metadata={"d": d, "rounds": r, "p": p, "noise": noise},
            ))
    stats = sinter.collect(
        num_workers=num_workers,
        tasks=tasks,
        decoders=list(decoders),
        custom_decoders={name: SinterDecoder(f) for name, f in decoders.items()},
        max_shots=max_shots,
        max_errors=max_errors,
        print_progress=print_progress,
    )
    results = [
        LerResult(
            decoder=s.decoder, d=s.json_metadata["d"], rounds=s.json_metadata["rounds"],
            p=s.json_metadata["p"], shots=s.shots, failures=s.errors, seconds=s.seconds,
        )
        for s in stats
    ]
    return sorted(results, key=lambda r: (r.decoder, r.d, r.rounds, r.p))
