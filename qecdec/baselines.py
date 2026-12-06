"""Baseline decoders.

Every decoder in the project, baselines and (from Phase 2) the NN, has the same interface,
`Decoder`: it's built from a detector error model and maps a batch of detection events to
predicted observable flips. `qecdec.evaluate` runs any `Decoder` through the same
evaluation paths.
"""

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


class NoFlipDecoder:
    """Always predicts "no flip". Its LER is the raw observable-flip rate; for tests."""

    def __init__(self, dem: stim.DetectorErrorModel):
        pass

    def decode_batch(self, dets: np.ndarray) -> np.ndarray:
        return np.zeros(len(dets), dtype=bool)
