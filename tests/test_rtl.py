"""Phase 4 Track B: the generated Verilog (qecdec.rtl) against the golden model.

The pure-Python tests always run. The simulation tests need Verilator (and Icarus for one
test); they're skipped if it isn't installed. CI installs both.

Random small models (10-12 inputs, so every input can be simulated) cover what the chosen
model may not: left shifts, reachable saturation, 1- and 2-bit activations, constant
(fully pruned) units, units nothing uses, unused inputs, and 2-8-bit weights.
"""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from qecdec import hwtools as hw
from qecdec.golden import GoldenLayer, GoldenModel
from qecdec.rtl import csd, floor_shift, generate, generate_file, plan

ROOT = Path(__file__).resolve().parent.parent
GOLDEN = ROOT / "results" / "si1000-cz-var" / "golden"
RTL = ROOT / "hw" / "rtl" / "qec_decoder.v"

needs_verilator = pytest.mark.skipif(not hw.have("verilator"), reason="Verilator not installed")
needs_icarus = pytest.mark.skipif(not hw.have("iverilog"), reason="Icarus not installed")


def random_model(seed: int, n_inputs: int = 10) -> GoldenModel:
    """A small random model whose units really use their inputs.

    Each layer is built from the actual activations of the one before (all 2^n_inputs
    inputs): biases are centered on the median accumulator, so units are neither always off
    nor always on, and shifts are set from each unit's actual maximum, from below it (the
    top saturates) to above it (left shifts where the range is small).
    """
    rng = np.random.default_rng(seed)
    widths = [int(rng.integers(4, 9)) for _ in range(int(rng.integers(1, 4)))]
    a = ((np.arange(1 << n_inputs)[:, None] >> np.arange(n_inputs)) & 1).astype(np.int64)
    layers, in_bits = [], 1
    for li, n_out in enumerate(widths + [1]):
        output = li == len(widths)
        n_in = a.shape[1]
        wb = int(rng.choice([2, 3, 4, 6, 8]))
        limit = (1 << (wb - 1)) - 1
        w = rng.integers(-limit, limit + 1, size=(n_out, n_in))
        w[rng.random(w.shape) < 0.3] = 0  # pruning
        if not output:
            w[0] = 0  # a constant unit
        w[:, -1] = 0  # an unused input, or a unit nothing uses
        raw = a @ w.T
        spread = (raw.max(0) - raw.min(0)) // 4 + 1
        b = -np.median(raw, 0).astype(np.int64) + rng.integers(-spread, spread + 1)
        if output:
            layers.append(GoldenLayer(w, b, wb, in_bits, None, None))
            break
        # The first hidden layer cycles through 1-4-bit activations across seeds.
        act = [1, 2, 3, 4][seed % 4] if li == 0 else int(rng.choice([2, 3, 4, 6, 8]))
        top = np.array([max(int(h), 1).bit_length() for h in (raw + b).max(0)])
        shift = np.maximum(top - act + rng.integers(-2, 2, size=n_out), -2)
        layer = GoldenLayer(w, b, wb, in_bits, shift, act)
        layers.append(layer)
        a, in_bits = layer.requantize(raw + b), act
    return GoldenModel(layers)


# --- Pure Python -------------------------------------------------------------------------

def test_csd():
    for w in range(-200, 201):
        digits = csd(w)
        assert sum(d << k for k, d in digits) == w
        ks = [k for k, _ in digits]
        assert all(b - a >= 2 for a, b in zip(ks, ks[1:]))  # non-adjacent
    assert max(len(csd(w)) for w in range(-7, 8)) == 2  # 4-bit weights: at most 2 addends


def test_floor_shift_matches_golden():
    layer = GoldenLayer(np.zeros((3, 1)), np.zeros(3), 2, 1, np.array([2, 0, -1]), 8)
    acc = np.arange(-20, 21)[:, None].repeat(3, 1)
    want = layer.requantize(acc)
    got = np.array([[min(max(floor_shift(int(v), s), 0), 255) for v, s in zip(row, [2, 0, -1])]
                    for row in acc])
    assert (got == want).all()


@pytest.mark.parametrize("seed", range(20))
def test_plan_ranges_are_sound(seed):
    """Every unit's accumulator stays inside the planned range on every input."""
    g = random_model(seed)
    p = plan(g)
    x = ((np.arange(1 << g.n_inputs)[:, None] >> np.arange(g.n_inputs)) & 1).astype(np.int64)
    a = x
    for layer, units in zip(g.layers, p.layers):
        acc = layer.accumulate(a)
        for u in units:
            v = acc[:, u.index] - (1 if u.is_output else 0)
            assert u.lo <= v.min() and v.max() <= u.hi
            if not u.is_output:
                act = layer.requantize(acc)[:, u.index]
                if u.const is not None:
                    assert (act == u.const).all()
                else:
                    assert u.out.lo <= act.min() and act.max() <= u.out.hi
                    assert act.max() < (1 << u.out.width)
        if not layer.is_output:
            a = layer.requantize(acc)


def test_generation_is_deterministic():
    g = random_model(3)
    assert generate(g, model="m").verilog == generate(g, model="m").verilog


def test_committed_rtl_is_up_to_date(tmp_path):
    """hw/rtl/qec_decoder.v is exactly what the generator makes from the chosen model."""
    generate_file(GOLDEN / "weights.json", tmp_path)
    assert (tmp_path / "qec_decoder.v").read_text() == RTL.read_text(), \
        "regenerate with: uv run hw/gen_rtl.py"
    assert json.loads((tmp_path / "qec_decoder.json").read_text()) == \
        json.loads(RTL.with_suffix(".json").read_text())


# --- Simulation --------------------------------------------------------------------------

def _check(golden: GoldenModel, tmp: Path, split: int = 0, stream_cycles: int = 20000):
    design = generate(golden, split=split, model="test")
    rtl = tmp / "qec_decoder.v"
    rtl.write_text(design.verilog)
    hw.lint(rtl)
    table = tmp / "table.bin"
    table.write_bytes(golden.truth_table().tobytes())
    tb = hw.build_tb(rtl, tmp / "build")
    latency = design.info["latency"]
    r = hw.run_tb(tb, table, latency, "exhaustive")
    assert r["checked"] == 1 << golden.n_inputs
    hw.run_tb(tb, table, latency, "stream", stream_cycles, 7)
    return design


@needs_verilator
@pytest.mark.parametrize("seed", range(4))
def test_random_models_match_golden(seed, tmp_path):
    _check(random_model(100 + seed, n_inputs=11), tmp_path, split=3 if seed % 2 else 0)


def test_edge_cases_are_covered():
    """The random models above do hit the generator's special cases."""
    seen = {"left shift": False, "saturation": False, "1-bit activation": False,
            "constant unit": False, "unused input": False}
    for seed in range(100, 104):
        g = random_model(seed, n_inputs=11)
        p = plan(g)
        for units in p.layers:
            for u in units:
                if u.is_output:
                    continue
                seen["left shift"] |= u.shift < 0 and u.live
                seen["saturation"] |= u.live and floor_shift(u.hi, u.shift) > (1 << u.act_bits) - 1
                seen["1-bit activation"] |= u.live and u.out.width == 1
                seen["constant unit"] |= u.const is not None
        seen["unused input"] |= len(p.used_inputs) < g.n_inputs
    assert all(seen.values()), seen


@needs_verilator
def test_chosen_model_exhaustive(tmp_path):
    """The committed RTL on every one of the 2^24 inputs (a few seconds in Verilator)."""
    golden = GoldenModel.load(GOLDEN / "weights.json")
    info = json.loads(RTL.with_suffix(".json").read_text())
    table = tmp_path / "table.bin"
    table.write_bytes(golden.truth_table().tobytes())
    hw.lint(RTL)
    tb = hw.build_tb(RTL, tmp_path / "build")
    assert hw.run_tb(tb, table, info["latency"], "exhaustive")["checked"] == 1 << 24
    hw.run_tb(tb, table, info["latency"], "vectors", GOLDEN / "inputs.hex",
              GOLDEN / "expected_flip.hex")
    hw.run_tb(tb, table, info["latency"], "stream", 300000, 1)


@needs_icarus
def test_chosen_model_icarus(tmp_path):
    info = json.loads(RTL.with_suffix(".json").read_text())
    r = hw.run_icarus(RTL, GOLDEN / "inputs.hex", GOLDEN / "expected_flip.hex",
                      info["latency"], info["n_inputs"], tmp_path)
    assert r["checked"] == 4026


@needs_verilator
def test_testbench_catches_a_wrong_bias(tmp_path):
    """A testbench that can't fail proves nothing: change one bias and it must fail."""
    golden = random_model(101, n_inputs=11)
    design = generate(golden)
    broken = GoldenModel([GoldenLayer(l.weight, l.bias + (i == 0), l.weight_bits, l.in_bits,
                                      l.shift, l.act_bits)
                          for i, l in enumerate(golden.layers)])
    assert (broken.truth_table() != golden.truth_table()).any()
    rtl = tmp_path / "qec_decoder.v"
    rtl.write_text(generate(broken).verilog)
    table = tmp_path / "table.bin"
    table.write_bytes(golden.truth_table().tobytes())
    tb = hw.build_tb(rtl, tmp_path / "build")
    with pytest.raises(hw.ToolError, match="FAIL"):
        hw.run_tb(tb, table, design.info["latency"], "exhaustive")
