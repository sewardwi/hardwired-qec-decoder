import functools
import hashlib
import pickle
from pathlib import Path

import numpy as np
import pytest
import torch

from qecdec.baselines import PyMatchingDecoder
from qecdec.data import EXPERIMENTS, TrainStream, fixed_shots, shot_seed
from qecdec.evaluate import decode_shots, paired_z
from qecdec.models import MLP, CheckpointDecoderFactory, NNDecoder, param_count
from qecdec.sim import DEFAULT_NOISE, NOISE_MODELS, detector_error_model, make_circuit, sample
from qecdec.train import (
    TrainConfig,
    lr_factor,
    load_checkpoint,
    save_checkpoint,
    train,
)

# --- Data -----------------------------------------------------------------------------


def test_train_stream_batches():
    stream = iter(TrainStream(3, [0.005], batch=512, seed=1, chunk_shots=4096))
    x, y = next(stream)
    assert x.shape == (512, 24) and x.dtype == torch.float32
    assert y.shape == (512,) and y.dtype == torch.float32
    assert set(x.unique().tolist()) <= {0.0, 1.0} and set(y.unique().tolist()) <= {0.0, 1.0}
    assert len([b for _, b in zip(range(20), stream)]) == 20  # runs past the first chunk


def test_train_stream_is_seeded():
    def first(seed):
        ps = EXPERIMENTS["si1000"].mixture_ps
        return next(iter(TrainStream(3, ps, batch=256, seed=seed, chunk_shots=1536)))

    (x1, y1), (x2, y2), (x3, _) = first(7), first(7), first(8)
    assert torch.equal(x1, x2) and torch.equal(y1, y2)
    assert not torch.equal(x1, x3)


def test_train_stream_mixes_ps_evenly():
    # Shots with no detection events (uniform noise): 84% at p = 0.1%, 18% at p = 1% (§2).
    # An even mixture of the two lands halfway between.
    def zero_fraction(ps):
        x, _ = next(iter(TrainStream(3, ps, batch=40_000, seed=3, chunk_shots=40_000,
                                     noise="uniform")))
        return (x.sum(1) == 0).float().mean().item()

    low_p, high_p, mix = zero_fraction([0.001]), zero_fraction([0.01]), zero_fraction([0.001, 0.01])
    assert mix == pytest.approx((low_p + high_p) / 2, abs=0.01)


def test_test_sets_are_fixed_and_disjoint():
    a, b = fixed_shots(3, 0.003, 1000), fixed_shots(3, 0.003, 1000)
    assert np.array_equal(a.dets, b.dets) and np.array_equal(a.obs, b.obs)
    assert a.dets.shape == (1000, 24) and a.dem.num_detectors == 24 and a.rounds == 3
    assert a.noise == DEFAULT_NOISE
    assert not np.array_equal(a.dets, fixed_shots(3, 0.003, 1000, split="val").dets)
    seeds = {shot_seed(split, 3, 3, p, noise) for split in ("test", "val")
             for noise, exp in EXPERIMENTS.items() for p in exp.test_ps}
    assert len(seeds) == 2 * sum(len(exp.test_ps) for exp in EXPERIMENTS.values())


def test_uniform_test_seeds_unchanged():
    # Uniform-noise test sets keep the seeds they had before SI1000 was added, so the
    # recorded uniform results still reproduce exactly.
    old = hashlib.sha256(b"qecdec|test|d=3|r=3|p=0.005").digest()
    assert shot_seed("test", 3, 3, 0.005, "uniform") == int.from_bytes(old[:8], "little")


@pytest.mark.parametrize("noise", NOISE_MODELS)
def test_experiment_settings(noise):
    exp = EXPERIMENTS[noise]
    assert set(exp.target_ps) <= set(exp.test_ps) and exp.train_p == max(exp.target_ps)
    assert exp.mixture_ps[0] == exp.mixture[0] and exp.mixture_ps[-1] == exp.mixture[1]
    assert len(exp.mixture_ps) == 6 and list(exp.mixture_ps) == sorted(exp.mixture_ps)


# --- Models ---------------------------------------------------------------------------


@pytest.mark.parametrize("width, depth", [(16, 1), (32, 2), (128, 3)])
def test_mlp_shape_and_param_count(width, depth):
    model = MLP(24, width, depth)
    assert model(torch.zeros(5, 24)).shape == (5,)
    assert param_count(model) == 25 * width + (depth - 1) * (width + 1) * width + width + 1
    assert MLP(**model.arch()).arch() == model.arch()


@pytest.mark.parametrize("d", [3, 5])  # d=5 (120 detectors) takes the other dedup path
def test_nn_decoder_dedup_matches_direct_evaluation(d):
    torch.manual_seed(0)
    circuit = make_circuit(d, d, 0.01)
    model = MLP(circuit.num_detectors, 16, 2)
    dets, _ = sample(circuit, 5000, seed=1)
    decoder = NNDecoder(model, batch=777)
    with torch.no_grad():  # center the logits so both predictions occur
        model.net[-1].bias -= float(np.median(decoder.logits(dets)))
    pred = decoder.decode_batch(dets)
    assert pred.shape == (5000,) and pred.dtype == np.bool_ and 0 < pred.mean() < 1
    assert np.array_equal(pred, decoder.logits(dets) > 0)


# --- Training -------------------------------------------------------------------------


def test_lr_schedule():
    factors = [lr_factor(step, 1000, 0.02) for step in range(1000)]
    assert factors[0] == pytest.approx(1 / 20) and factors[19] == pytest.approx(1.0)
    assert max(factors) == pytest.approx(1.0) and factors[-1] < 1e-4
    assert all(a >= b for a, b in zip(factors[20:], factors[21:]))


def test_config_names_and_round_trip():
    assert TrainConfig(width=64, depth=2, train_ps=(0.003,)).name == "d3-si1000-cz-var-w64x2-p0.3"
    assert TrainConfig(width=64, depth=2, train_ps=(0.003,), noise="si1000").name == (
        "d3-si1000-w64x2-p0.3")
    cfg = TrainConfig(width=8, depth=3, train_ps=EXPERIMENTS["uniform"].mixture_ps,
                      noise="uniform", seed=2)
    assert cfg.name == "d3-uniform-w8x3-mix0.1-1-s2"
    assert TrainConfig.from_dict(cfg.to_dict()) == cfg
    assert cfg.key() != TrainConfig.from_dict({**cfg.to_dict(), "noise": "si1000"}).key()


def test_checkpoint_round_trip_and_factory(tmp_path):
    result = train(TrainConfig(width=16, depth=1, samples=4 * 1024, batch=1024))
    path = tmp_path / "model.pt"
    save_checkpoint(path, result)
    model, ckpt = load_checkpoint(path)
    assert TrainConfig.from_dict(ckpt["config"]) == result.config
    x = torch.rand(100, 24).round()
    assert torch.equal(model(x), result.model(x))

    factory = pickle.loads(pickle.dumps(CheckpointDecoderFactory(path)))  # Sinter needs this
    assert isinstance(factory(detector_error_model(make_circuit(3, 3, 0.005))), NNDecoder)
    with pytest.raises(ValueError):
        factory(detector_error_model(make_circuit(5, 5, 0.005)))


def test_short_training_learns_and_all_zero_input_predicts_no_flip():
    # 2^22 fresh shots at uniform p = 1% (about 4 s): enough to learn far more than "never
    # flip" (LER about 0.07 vs. 0.19), though not yet to match PyMatching (0.06).
    cfg = TrainConfig(width=32, depth=2, train_ps=(0.01,), noise="uniform", samples=2**22,
                      batch=4096, lr=1e-2)
    result = train(cfg)
    assert result.history[-1]["loss"] < result.history[0]["loss"]

    ts = fixed_shots(3, 0.01, 50_000, noise="uniform", split="unit-test")
    decoder = NNDecoder(result.model)
    nn_ler = np.mean(decoder.decode_batch(ts.dets) != ts.obs)
    assert nn_ler < 0.6 * ts.obs.mean(), f"NN LER {nn_ler:.3f}, never-flip {ts.obs.mean():.3f}"

    # The plan's unit test: the all-zero input, the most common input in practice, must
    # predict "no flip".
    assert not decoder.decode_batch(np.zeros((1, 24), dtype=bool))[0]
    assert decoder.logits(np.zeros((1, 24), dtype=bool))[0] < 0


# The models the Phase 2 sweep keeps for Phase 3: for each noise model, the chosen model and
# the candidates with margin (scripts/nn_float_sweep.py).
KEPT = sorted((Path(__file__).parent.parent / "results").glob("*/models/nn_float_*.pt"))


@functools.lru_cache
def ci_shots(noise: str, p: float):
    return fixed_shots(3, p, EXPERIMENTS[noise].test_shots[p] // 2, noise=noise, split="ci")


@pytest.mark.skipif(not KEPT, reason="no Phase 2 models in results/*/models yet")
@pytest.mark.parametrize("path", KEPT, ids=lambda path: path.stem)
def test_kept_models_match_pymatching(path):
    # Phase 3 starts from these, so guard them: none may be clearly worse than PyMatching
    # on shots the sweep never scored, at the top two target p of its noise model.
    model, ckpt = load_checkpoint(path)
    noise = ckpt["config"]["noise"]
    decoder = NNDecoder(model)
    assert not decoder.decode_batch(np.zeros((1, model.n_inputs), dtype=bool))[0]
    for p in sorted(EXPERIMENTS[noise].target_ps)[-2:]:
        ts = ci_shots(noise, p)
        _, failed = decode_shots({"pm": PyMatchingDecoder, "nn": decoder},
                                 ts.dem, ts.dets, ts.obs, d=3, rounds=3, p=p)
        z = paired_z(failed["pm"], failed["nn"])
        assert z > -4.0, f"{path.name} at p={p}: paired z vs. PyMatching = {z:.1f}"
