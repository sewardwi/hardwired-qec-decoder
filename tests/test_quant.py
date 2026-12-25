"""Phase 3: the quantized models, the golden model (the RTL spec), and the exports."""

import glob
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from qecdec.baselines import PyMatchingDecoder
from qecdec.data import EXPERIMENTS, fixed_shots
from qecdec.evaluate import decode_shots, paired_z
from qecdec.export import read_hex, vector_words, write_qonnx, write_test_vectors
from qecdec.golden import GoldenLayer, GoldenModel, pack_words, signed_bits, unpack_words
from qecdec.models import NNDecoder
from qecdec.quant import (
    QuantConfig,
    QuantMLP,
    checkpoint_path,
    load_quant_checkpoint,
    pow2_exponent,
    sparsity_of,
    train_quant,
)
from qecdec.train import load_checkpoint

PARENT = "results/si1000-cz-var/models/nn_float_d3-si1000-cz-var-w16x3-mix0.05-0.5.pt"


def random_golden(rng, n_inputs=10, width=6, depth=2, weight_bits=3, act_bits=3,
                  per_unit=True) -> GoldenModel:
    layers, fan_in, in_bits = [], n_inputs, 1
    limit = (1 << (weight_bits - 1)) - 1
    for i in range(depth + 1):
        out = 1 if i == depth else width
        hidden = i < depth
        shift = (rng.integers(-1, 3, out) if per_unit else np.full(out, 1)) if hidden else None
        layers.append(GoldenLayer(weight=rng.integers(-limit, limit + 1, (out, fan_in)),
                                  bias=rng.integers(-8, 9, out), weight_bits=weight_bits,
                                  in_bits=in_bits, shift=shift,
                                  act_bits=act_bits if hidden else None))
        fan_in, in_bits = out, act_bits
    return GoldenModel(layers)


# --- Golden model arithmetic ------------------------------------------------------------


def test_signed_bits():
    assert [signed_bits(lo, hi) for lo, hi in
            [(0, 0), (-1, 0), (0, 1), (-2, 1), (-3, 1), (0, 127), (-128, 127), (-129, 0)]] == \
        [1, 1, 2, 2, 3, 8, 8, 9]


def test_requantize_is_floor_shift_then_clamp():
    layer = GoldenLayer(weight=np.zeros((4, 1)), bias=np.zeros(4), weight_bits=2, in_bits=1,
                        shift=[2, 2, 0, -1], act_bits=3)
    acc = np.array([[-9, 6, 5, 3], [11, -1, 9, -1], [31, 3, -4, 4]])
    # unit 0: floor(acc / 4) clamped to [0, 7]: -9 -> -3 -> 0, 11 -> 2, 31 -> 7 (saturates)
    # unit 1: 6 -> 1, -1 -> -1 -> 0 (floor, not truncation toward zero), 3 -> 0
    # unit 2: no shift: 5, 9 -> 7, -4 -> 0.   unit 3: left shift: 3 -> 6, -1 -> 0, 4 -> 7
    assert layer.requantize(acc).tolist() == [[0, 1, 5, 6], [2, 0, 7, 0], [7, 0, 0, 7]]


def test_golden_by_hand():
    hidden = GoldenLayer(weight=[[1, -1, 1], [0, 1, 1]], bias=[0, -1], weight_bits=2, in_bits=1,
                         shift=[0, 0], act_bits=2)
    out = GoldenLayer(weight=[[1, -1]], bias=[0], weight_bits=2, in_bits=2, shift=None,
                      act_bits=None)
    g = GoldenModel([hidden, out])
    x = np.array([[0, 0, 0], [1, 0, 1], [0, 1, 1], [1, 1, 1]])
    # hidden acc: [0, -1], [2, -1], [0, 1], [1, 1] -> clamp: [0, 0], [2, 0], [0, 1], [1, 1]
    # out acc: 0, 2, -1, 0 -> flip only for the second
    assert g.forward(x).tolist() == [0, 2, -1, 0]
    assert g.decode_batch(x.astype(bool)).tolist() == [False, True, False, False]
    assert g.cost() == {"nonzero_weights": 7, "weights": 8, "cost_proxy": 14, "bops": 18,
                        "acc_bits": [3, 3]}


def test_acc_range_is_safe_and_tight():
    rng = np.random.default_rng(0)
    g = random_golden(rng)
    x = unpack_words(np.arange(1 << g.n_inputs), g.n_inputs)
    first = g.layers[0]
    acc = first.accumulate(x.astype(np.int64))
    lo, hi = first.acc_range()
    # Binary inputs reach both extremes of the first layer exactly.
    assert np.array_equal(acc.min(0), lo) and np.array_equal(acc.max(0), hi)
    for layer, a_in in zip(g.layers[1:], g.activations(x)[:-1]):
        acc = layer.accumulate(a_in)
        lo, hi = layer.acc_range()
        assert (acc >= lo).all() and (acc <= hi).all()
        assert -(1 << (layer.acc_bits - 1)) <= lo.min() and hi.max() < (1 << (layer.acc_bits - 1))


def test_truth_table_matches_forward():
    rng = np.random.default_rng(1)
    for n in (9, 10):
        g = random_golden(rng, n_inputs=n)
        table = np.unpackbits(g.truth_table(chunk=100), bitorder="little")[:1 << n].astype(bool)
        x = unpack_words(np.arange(1 << n), n)
        assert np.array_equal(table, g.forward(x) > 0)


def test_golden_json_round_trip(tmp_path):
    g = random_golden(np.random.default_rng(2))
    g.save(tmp_path / "g.json", note="test")
    g2 = GoldenModel.load(tmp_path / "g.json")
    x = unpack_words(np.arange(1 << g.n_inputs), g.n_inputs)
    assert np.array_equal(g.forward(x), g2.forward(x)) and g2.cost() == g.cost()
    data = json.loads((tmp_path / "g.json").read_text())
    assert data["note"] == "test" and data["layers"][0]["acc_bits"] == g.layers[0].acc_bits
    data["layers"][0]["acc_bits"] += 1
    with pytest.raises(ValueError):
        GoldenModel.from_dict(data)


def test_golden_rejects_bad_models():
    with pytest.raises(ValueError):  # 3 doesn't fit a 2-bit narrow-range weight (±1)
        GoldenLayer(weight=[[3]], bias=[0], weight_bits=2, in_bits=1, shift=None, act_bits=None)
    hidden = GoldenLayer(weight=[[1, 1]], bias=[0], weight_bits=2, in_bits=1, shift=[0],
                         act_bits=2)
    with pytest.raises(ValueError):  # the output layer must come last
        GoldenModel([hidden])
    out = GoldenLayer(weight=[[1]], bias=[0], weight_bits=2, in_bits=3, shift=None, act_bits=None)
    with pytest.raises(ValueError):  # in_bits must match the previous layer's act_bits
        GoldenModel([hidden, out])
    with pytest.raises(ValueError):  # inputs must be 0/1
        GoldenModel([hidden, GoldenLayer(weight=[[1]], bias=[0], weight_bits=2, in_bits=2,
                                         shift=None, act_bits=None)]).forward(np.array([[2, 0]]))


def test_pack_unpack_words():
    rng = np.random.default_rng(3)
    dets = rng.random((100, 24)) < 0.3
    words = pack_words(dets)
    assert np.array_equal(unpack_words(words, 24).astype(bool), dets)
    assert pack_words(np.eye(24, dtype=bool)).tolist() == [1 << i for i in range(24)]


def test_pow2_exponent():
    assert pow2_exponent(1.0) == 0 and pow2_exponent(0.125) == 3 and pow2_exponent(4.0) == -2
    with pytest.raises(ValueError):
        pow2_exponent(0.3)


# --- Brevitas model vs. the golden model -------------------------------------------------


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """A short QAT + pruning run from a committed float model (not a useful decoder)."""
    torch.set_num_threads(2)
    cfg = QuantConfig(parent=PARENT, weight_bits=3, act_bits=4,
                      samples=2**17, prune_samples=2**16, sparsity=(0.5, 0.8), batch=2048)
    out = tmp_path_factory.mktemp("quant")
    return cfg, train_quant(cfg, out)


def high_weight_inputs(n, n_inputs=24, seed=0):
    """0/1 inputs with every density from empty to full, so saturation gets exercised."""
    rng = np.random.default_rng(seed)
    return (rng.random((n, n_inputs)) < rng.random((n, 1))).astype(np.float32)


def test_stages_saved(trained):
    cfg, stages = trained
    assert [s.final_sparsity for s, _ in stages] == [0.0, 0.5, 0.8]
    assert [s.name for s, _ in stages] == [
        "d3-si1000-cz-var-w16x3-mix0.05-0.5-w3a4",
        "d3-si1000-cz-var-w16x3-mix0.05-0.5-w3a4-sp50",
        "d3-si1000-cz-var-w16x3-mix0.05-0.5-w3a4-sp80"]
    assert all(path.exists() and path == checkpoint_path(path.parent, s) for s, path in stages)


def test_golden_matches_brevitas_exactly(trained):
    x = high_weight_inputs(50_000)
    for _, path in trained[1]:
        model, _ = load_quant_checkpoint(path)
        golden = model.to_golden()
        with torch.no_grad():
            brevitas = model(torch.from_numpy(x)).double().numpy()
        # Not approximately: the same numbers, because every scale is a power of two.
        assert np.array_equal(golden.logits(x.astype(np.uint8)), brevitas)
        assert np.array_equal(golden.decode_batch(x.astype(bool)), brevitas > 0)


def test_quantizers_are_what_the_golden_model_assumes(trained):
    model, _ = load_quant_checkpoint(trained[1][0][1])
    x = torch.from_numpy(high_weight_inputs(1000))
    q = model.inp(x)
    assert float(q.scale) == 1.0 and torch.equal(q.value, x)  # inputs pass through exactly
    golden = model.to_golden()
    for lin, layer in zip(model.linears(), golden.layers):
        qw = lin.quant_weight()
        assert qw.scale.numel() == layer.n_out  # one scale per unit
        assert int(qw.int().abs().max()) <= 3  # 3-bit narrow range
    assert all(layer.act_bits == 4 for layer in golden.layers[:-1])


def test_pruning(trained):
    cfg, stages = trained
    masks = []
    for (stage, path), target in zip(stages, [0.0, 0.5, 0.8]):
        model, _ = load_quant_checkpoint(path)
        assert sparsity_of(model) == pytest.approx(target, abs=0.002)
        masks.append(torch.cat([lin.weight.flatten() == 0 for lin in model.linears()[:-1]]))
    assert (masks[2] | ~masks[1]).all()  # weights pruned at 50% stay pruned at 80%
    model, _ = load_quant_checkpoint(stages[2][1])
    assert (model.linears()[-1].weight != 0).all()  # the output layer isn't pruned
    cost = [load_quant_checkpoint(p)[0].to_golden().cost()["nonzero_weights"] for _, p in stages]
    assert cost[0] >= cost[1] > cost[2]


def test_checkpoint_round_trip(trained):
    cfg, stages = trained
    model, ckpt = load_quant_checkpoint(stages[0][1])
    # Unpruned configs don't store prune_samples (it doesn't change them), so compare keys.
    assert QuantConfig.from_dict(ckpt["config"]).key() == cfg.stages()[0].key()
    assert ckpt["parent_config"]["width"] == 16 and ckpt["arch"]["per_channel"] is True
    twin = QuantMLP(**ckpt["arch"])
    twin.load_state_dict(model.state_dict())
    x = torch.from_numpy(high_weight_inputs(2000))
    with torch.no_grad():
        assert torch.equal(twin.eval()(x), model(x))


def test_load_float_copies_weights():
    parent, _ = load_checkpoint(PARENT)
    model = QuantMLP(24, 16, 3, 8, 8)
    model.load_float(parent)
    assert QuantConfig(parent=PARENT, per_channel=False).name.endswith("-w4a4-layerscale")
    for lin, flin in zip(model.linears(), [m for m in parent.net if isinstance(m, torch.nn.Linear)]):
        assert torch.equal(lin.weight, flin.weight) and torch.equal(lin.bias, flin.bias)


def test_quant_config():
    cfg = QuantConfig(parent=PARENT, weight_bits=4, act_bits=6, sparsity=(0.5, 0.7))
    assert cfg.name == "d3-si1000-cz-var-w16x3-mix0.05-0.5-w4a6-sp70"
    assert QuantConfig.from_dict(cfg.to_dict()) == cfg
    # The data stream ignores the schedule, so a schedule's prefix replays the same data.
    assert len({s.stream_seed() for s in cfg.stages()}) == 1
    assert cfg.stream_seed() != QuantConfig(parent=PARENT, weight_bits=3, act_bits=6).stream_seed()
    # prune_samples doesn't change an unpruned model, so it doesn't change its key.
    assert cfg.stages()[0].key() == QuantConfig(parent=PARENT, weight_bits=4, act_bits=6,
                                                 prune_samples=123).key()
    for bad in [dict(sparsity=(0.7, 0.5)), dict(sparsity=(1.0,)), dict(init="zeros")]:
        with pytest.raises(ValueError):
            QuantConfig(parent=PARENT, **bad)


# --- Exports ----------------------------------------------------------------------------


def test_test_vectors(trained, tmp_path):
    model, _ = load_quant_checkpoint(trained[1][1][1])
    golden = model.to_golden()
    shots = fixed_shots(3, 0.003, 200, split="vectors")
    words, categories = vector_words(golden, {"stim p=0.3%": shots.dets}, n_random=100, seed=0)
    summary = write_test_vectors(golden, words, categories, tmp_path)
    assert summary["vectors"] == 1 + 1 + 24 + 100 + 200
    assert read_hex(tmp_path / "inputs.hex").tolist()[:3] == [0, (1 << 24) - 1, 1]
    inputs = read_hex(tmp_path / "inputs.hex")
    acc = golden.forward(unpack_words(inputs, 24))
    bits = summary["acc_bits"]
    stored = read_hex(tmp_path / "expected_acc.hex")
    assert np.array_equal(np.where(stored >= 1 << (bits - 1), stored - (1 << bits), stored), acc)
    assert np.array_equal(read_hex(tmp_path / "expected_flip.hex"), (acc > 0).astype(int))
    assert np.array_equal(inputs[-200:], pack_words(shots.dets))
    lines = (tmp_path / "inputs.hex").read_text().splitlines()
    assert lines[0].startswith("//") and all(len(line) == 6 for line in lines[1:])


def test_qonnx_export(trained, tmp_path):
    import onnx

    model, _ = load_quant_checkpoint(trained[1][0][1])
    write_qonnx(model, tmp_path / "model.onnx")
    graph = onnx.load(tmp_path / "model.onnx").graph
    ops = [node.op_type for node in graph.node]
    # The input must not be exported as BipolarQuant, which would mean ±1 instead of 0/1.
    assert "BipolarQuant" not in ops and ops.count("Gemm") == 4 and ops.count("Relu") == 3
    assert list(tmp_path.iterdir()) == [tmp_path / "model.onnx"]  # one file, weights inline


# --- Kept models (results/<noise>/quant/) ------------------------------------------------

KEPT = sorted(glob.glob("results/*/quant/models/*.pt"))


@pytest.mark.parametrize("path", KEPT, ids=[Path(p).stem for p in KEPT])
def test_kept_quantized_models(path):
    """Each kept model's golden JSON matches its checkpoint, and it decodes as recorded."""
    model, ckpt = load_quant_checkpoint(path)
    golden = GoldenModel.load(Path(path).with_suffix(".json"))
    x = high_weight_inputs(20_000, seed=5)
    with torch.no_grad():
        assert np.array_equal(golden.logits(x.astype(np.uint8)), model(torch.from_numpy(x)).double().numpy())
    noise = ckpt["parent_config"]["noise"]
    exp = EXPERIMENTS[noise]
    p = exp.target_ps[len(exp.target_ps) // 2]
    shots = fixed_shots(3, p, exp.test_shots[p] // 4, noise=noise, split="ci")
    _, failed = decode_shots({"pm": PyMatchingDecoder, "golden": golden, "nn": NNDecoder(model)},
                             shots.dem, shots.dets, shots.obs, d=3, rounds=3, p=p)
    assert np.array_equal(failed["golden"], failed["nn"])
    assert paired_z(failed["pm"], failed["golden"]) > -5  # not grossly worse than PyMatching
