"""Baseline and reference decoders.

Every decoder in the project, these and the NN (`qecdec.models.NNDecoder`), has the same
interface, `Decoder`: it's built from a detector error model and maps a batch of detection
events to predicted observable flips. `qecdec.evaluate` runs any `Decoder` through the same
evaluation paths.

- `PyMatchingDecoder`: the accuracy target.
- `CorrelatedMatchingDecoder`: a stronger reference at d=5 only (docs/PLAN.md §2).
- `LookupTableDecoder`: the d=3 accuracy reference, a table over every possible input.
"""

import hashlib
from pathlib import Path
from typing import Protocol

import numpy as np
import pymatching
import stim


class Decoder(Protocol):
    """A decoder compiled for one circuit (one d, rounds and p)."""

    def decode_batch(self, dets: np.ndarray) -> np.ndarray:
        """bool [shots, num_detectors] detection events -> bool [shots] predicted flips."""
        ...


class DecoderFactory(Protocol):
    """Builds a `Decoder` from a detector error model (see `qecdec.sim.detector_error_model`).

    Factories are passed to Sinter's worker processes, so they must be picklable: a
    module-level class or function, not a lambda.
    """

    def __call__(self, dem: stim.DetectorErrorModel) -> Decoder: ...


class PyMatchingDecoder:
    """Minimum-weight perfect matching (PyMatching), the project's accuracy baseline."""

    def __init__(self, dem: stim.DetectorErrorModel):
        if dem.num_observables != 1:
            raise ValueError(f"expected 1 logical observable, got {dem.num_observables}")
        self.matching = pymatching.Matching.from_detector_error_model(dem)

    def decode_batch(self, dets: np.ndarray) -> np.ndarray:
        return self.matching.decode_batch(dets)[:, 0].astype(bool)


class CorrelatedMatchingDecoder:
    """PyMatching with correlated matching (`enable_correlations=True`).

    It reweights the matching graph using the correlations between X- and Z-type detection
    events that plain matching ignores. At d=5 that lowers the LER by 11-29%; at d=3 it's no
    better, and worse at low p (docs/PLAN.md §2), so it's only a reference for d=5.
    """

    def __init__(self, dem: stim.DetectorErrorModel):
        if dem.num_observables != 1:
            raise ValueError(f"expected 1 logical observable, got {dem.num_observables}")
        self.matching = pymatching.Matching.from_detector_error_model(dem, enable_correlations=True)

    def decode_batch(self, dets: np.ndarray) -> np.ndarray:
        return self.matching.decode_batch(dets, enable_correlations=True)[:, 0].astype(bool)


def syndrome_index(dets: np.ndarray) -> np.ndarray:
    """Each shot's detection events as an integer: detector k is bit k. At most 32 detectors."""
    dets = np.asarray(dets, dtype=bool)
    if dets.shape[1] > 32:
        raise ValueError(f"syndrome_index supports up to 32 detectors, got {dets.shape[1]}")
    return _packed_index(np.packbits(dets, axis=1, bitorder="little"))


def _packed_index(packed: np.ndarray) -> np.ndarray:
    # Little-endian bit-packed rows (Stim's and numpy's bitorder="little") -> integers.
    index = np.zeros(len(packed), dtype=np.int64)
    for i in range(packed.shape[1]):
        index |= packed[:, i].astype(np.int64) << (8 * i)
    return index


class LookupTableDecoder:
    """The d=3 accuracy reference: a table over every possible input, built from samples.

    Draws `train_shots` shots from the detector error model and maps each possible set of
    detection events (2**num_detectors of them; 16.7M at d=3) to the observable value seen
    most often with it. Inputs seen fewer than `min_count` times in training go to plain
    PyMatching instead. Scored on independent shots, its LER bounds the best achievable
    LER from above. It's a reference, not a hardware candidate (docs/PLAN.md §2).

    Building the table takes about 10 s per 10^8 shots. Pass `cache_dir` to keep built
    tables on disk (about 4 MB each at d=3), keyed by the DEM and the settings.

    To pass settings through the `DecoderFactory` interface, use `functools.partial`:
    `partial(LookupTableDecoder, train_shots=10**8, cache_dir=".cache/lut")`.
    """

    MAX_DETECTORS = 26  # 2**27 int64 counters = 1 GiB while building

    def __init__(
        self,
        dem: stim.DetectorErrorModel,
        *,
        train_shots: int = 100_000_000,
        seed: int = 3_000_000_000,  # distinct from the seeds used for test sets
        min_count: int = 1,
        cache_dir: str | Path | None = None,
        chunk: int = 10_000_000,
    ):
        n = dem.num_detectors
        if n > self.MAX_DETECTORS:
            raise ValueError(f"a lookup table needs 2**{n} entries; at most "
                             f"{self.MAX_DETECTORS} detectors are supported")
        if dem.num_observables != 1:
            raise ValueError(f"expected 1 logical observable, got {dem.num_observables}")
        self.num_detectors = n
        self.fallback = PyMatchingDecoder(dem)

        # Stim's random stream depends on the shots per call, so `chunk` is part of the key.
        settings = f"{dem}|{train_shots}|{seed}|{min_count}|{chunk}|{stim.__version__}"
        key = hashlib.sha256(settings.encode()).hexdigest()[:16]
        path = Path(cache_dir) / f"lut-{n}det-{key}.npz" if cache_dir is not None else None
        if path is not None and path.exists():
            with np.load(path) as f:
                self.flip = np.unpackbits(f["flip"], count=2**n, bitorder="little").astype(bool)
                self.known = np.unpackbits(f["known"], count=2**n, bitorder="little").astype(bool)
            return

        counts = np.zeros(2 ** (n + 1), dtype=np.int64)  # [2 * index + observable]
        sampler = dem.compile_sampler(seed=seed)
        remaining = train_shots
        while remaining > 0:
            shots = min(chunk, remaining)
            dets, obs, _ = sampler.sample(shots, bit_packed=True)
            counts += np.bincount(_packed_index(dets) * 2 + (obs[:, 0] & 1),
                                  minlength=2 ** (n + 1))
            remaining -= shots
        no_flip, flip = counts[0::2], counts[1::2]
        self.flip = flip > no_flip  # ties (including unseen inputs) predict "no flip"
        self.known = no_flip + flip >= min_count
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(path, flip=np.packbits(self.flip, bitorder="little"),
                     known=np.packbits(self.known, bitorder="little"))

    def decode_batch(self, dets: np.ndarray) -> np.ndarray:
        index = syndrome_index(dets)
        pred = self.flip[index]
        unknown = ~self.known[index]
        if unknown.any():
            pred[unknown] = self.fallback.decode_batch(np.asarray(dets)[unknown])
        return pred

    def coverage(self, dets: np.ndarray) -> float:
        """Fraction of shots the table answers itself, without the fallback."""
        return float(self.known[syndrome_index(dets)].mean())


class NoFlipDecoder:
    """Always predicts "no flip". Its LER is the raw observable-flip rate; for tests."""

    def __init__(self, dem: stim.DetectorErrorModel):
        pass

    def decode_batch(self, dets: np.ndarray) -> np.ndarray:
        return np.zeros(len(dets), dtype=bool)
