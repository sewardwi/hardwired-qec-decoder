"""Experiment settings, training batches and fixed test sets for the NN decoder (Phase 2).

`EXPERIMENTS` holds the Phase 2 settings for each noise model (`qecdec.sim.NOISE_MODELS`):
the test points, the target range, and the two training setups. Training data is fresh
Stim samples for every batch (`TrainStream`), so there's no fixed training set to overfit.
Test sets (`fixed_shots`) are fixed and seeded, and every decoder is scored on the same
test shots (`qecdec.evaluate.decode_shots`).

Seeds: test-set seeds are hashes of (split, noise, d, rounds, p); training seeds come from
`numpy.random.SeedSequence`. Both are 64-bit, so they don't collide in practice. As with
`qecdec.sim.sample`, a seed reproduces the same shots only with the same Stim version on
the same CPU architecture.
"""

import hashlib
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np
import stim
import torch

from qecdec.sim import DEFAULT_NOISE, detector_error_model, make_circuit, sample


@dataclass(frozen=True)
class Experiment:
    """Phase 2 settings for one noise model, at d = 3."""

    # p -> test shots, sized for about 3,000-7,000 PyMatching failures at d = 3, which
    # resolves a 3% LER difference between two decoders on the same shots (`paired_z`).
    test_shots: dict[float, int]
    target_ps: tuple[float, ...]  # where the NN must match PyMatching
    train_p: float  # the "single" training setup: the top of the target range
    mixture: tuple[float, float]  # the "mix" training setup spans this range of p

    @property
    def test_ps(self) -> tuple[float, ...]:
        return tuple(self.test_shots)

    @property
    def mixture_ps(self) -> tuple[float, ...]:
        """Six values spaced evenly in log p across `mixture`."""
        return tuple(float(f"{p:.3g}") for p in np.geomspace(*self.mixture, 6))


EXPERIMENTS = {
    # The SI1000 models (all three circuits share these settings). Today's superconducting
    # chips sit at about p = 0.15-0.3% (Willow: measurement error 0.77% = 5p at p = 0.15%;
    # CZ error 0.33%), and the d=3/d=5 threshold is about 0.5%, so the target range runs
    # from next-generation hardware (0.05%) to today's (0.3%).
    "si1000": Experiment(
        test_shots={0.0005: 8_000_000, 0.001: 2_000_000, 0.0015: 1_000_000,
                    0.002: 600_000, 0.003: 300_000, 0.005: 120_000},
        target_ps=(0.0005, 0.001, 0.0015, 0.002, 0.003),
        train_p=0.003,
        mixture=(0.0005, 0.005),
    ),
    # The comparison model, at the same p values as the Phase 1 baseline sweep.
    "uniform": Experiment(
        test_shots={0.001: 5_000_000, 0.002: 2_000_000, 0.003: 1_000_000,
                    0.005: 400_000, 0.007: 200_000, 0.01: 100_000},
        target_ps=(0.001, 0.002, 0.003, 0.005),
        train_p=0.005,
        mixture=(0.001, 0.01),
    ),
}
EXPERIMENTS["si1000-cz"] = EXPERIMENTS["si1000-cz-var"] = EXPERIMENTS["si1000"]


def shot_seed(split: str, d: int, rounds: int, p: float, noise: str = DEFAULT_NOISE) -> int:
    """Fixed 64-bit seed for one fixed shot set, e.g. split="test"."""
    # Uniform-noise sets keep the seeds they had before SI1000 was added, so results
    # recorded then still reproduce exactly.
    tag = "" if noise == "uniform" else f"|noise={noise}"
    digest = hashlib.sha256(f"qecdec|{split}{tag}|d={d}|r={rounds}|p={p!r}".encode()).digest()
    return int.from_bytes(digest[:8], "little")


@dataclass(frozen=True)
class ShotSet:
    """Fixed, seeded shots of one experiment, plus its DEM for building decoders."""

    noise: str
    d: int
    rounds: int
    p: float
    seed: int
    dem: stim.DetectorErrorModel
    dets: np.ndarray  # bool [shots, num_detectors]
    obs: np.ndarray  # bool [shots]


def fixed_shots(d: int, p: float, shots: int | None = None, *, noise: str = DEFAULT_NOISE,
                rounds: int | None = None, split: str = "test") -> ShotSet:
    """The fixed test set for (noise, d, rounds, p).

    `shots` defaults to the experiment's test-set size for that p. Use another `split`
    (e.g. "val") for a disjoint set with the same settings.
    """
    rounds = d if rounds is None else rounds
    if shots is None:
        shots = EXPERIMENTS[noise].test_shots[p]
    circuit = make_circuit(d, rounds, p, noise)
    seed = shot_seed(split, d, rounds, p, noise)
    dets, obs = sample(circuit, shots, seed)
    return ShotSet(noise, d, rounds, p, seed, detector_error_model(circuit), dets, obs)


class TrainStream:
    """Endless training batches of fresh Stim samples, mixed evenly over `ps`.

    Yields (x, y): x is float32 [batch, num_detectors] with 0/1 detection events, y is
    float32 [batch] with 1 where the observable flipped. Samples are drawn in chunks of
    about `chunk_shots`, an equal share at each p, shuffled together, then cut into
    batches. The same seed gives the same batches.
    """

    def __init__(self, d: int, ps: Sequence[float], *, batch: int, seed: int,
                 noise: str = DEFAULT_NOISE, rounds: int | None = None,
                 chunk_shots: int = 2**20):
        if not ps:
            raise ValueError("need at least one p")
        rounds = d if rounds is None else rounds
        self.batch = batch
        self.per_p = max(batch, chunk_shots // len(ps))
        seeds = np.random.SeedSequence(seed).spawn(len(ps) + 1)
        circuits = [make_circuit(d, rounds, p, noise) for p in ps]
        self.num_detectors = circuits[0].num_detectors
        self.samplers = [c.compile_detector_sampler(seed=int(s.generate_state(1, np.uint64)[0]))
                         for c, s in zip(circuits, seeds)]
        self.rng = np.random.default_rng(seeds[-1])

    def __iter__(self) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        while True:
            x, y = self._chunk()
            for i in range(0, len(y) - self.batch + 1, self.batch):
                yield x[i:i + self.batch], y[i:i + self.batch]

    def _chunk(self) -> tuple[torch.Tensor, torch.Tensor]:
        parts = [s.sample(self.per_p, separate_observables=True, bit_packed=True)
                 for s in self.samplers]
        dets = np.concatenate([d for d, _ in parts])
        obs = np.concatenate([o[:, 0] & 1 for _, o in parts])
        order = self.rng.permutation(len(obs))
        x = np.unpackbits(dets[order], axis=1, count=self.num_detectors, bitorder="little")
        return torch.from_numpy(x).float(), torch.from_numpy(obs[order]).float()
