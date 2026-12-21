# Hardwired QEC Decoder

[![CI](https://github.com/sewardwi/hardwired-qec-decoder/actions/workflows/ci.yml/badge.svg)](https://github.com/sewardwi/hardwired-qec-decoder/actions/workflows/ci.yml)

A small neural-network decoder for the surface code, compiled into fixed-function FPGA logic.

The network's weights are constants built into the circuit. There's no weight memory and no processor. Detection events go in, and a "logical flip / no flip" bit comes out a fixed number of clock cycles later. The goal is to match a standard matching decoder (PyMatching) on accuracy, with tens of nanoseconds of latency instead of software timescales.

> **Status:** Phases 1 and 2 are done: the simulation and PyMatching baseline, and a float NN decoder that matches or beats PyMatching at d=3 (below), under hardware-realistic SI1000 noise. The code is in [`qecdec/`](qecdec/), with tests in [`tests/`](tests/) that run in CI on every push and pull request. Quantizing and pruning the network (Phase 3) is next. See [docs/PLAN.md](docs/PLAN.md) for the full plan.

## Approach

1. **Simulate:** generate syndrome data for the rotated surface code with [Stim](https://github.com/quantumlib/Stim), under SI1000 noise: a standard superconducting-inspired model in which measurement fails 5× as often as a two-qubit gate and qubits pick up errors while waiting for slow measurements, roughly as on Google's Willow chip. A simpler uniform-noise model, where every operation fails equally often, is kept as a comparison.
2. **Baseline:** decode the same data with [PyMatching](https://github.com/oscarhiggott/PyMatching) to get the accuracy target.
3. **Train:** train a small MLP in PyTorch, then quantize and prune it so it's cheap in hardware.
4. **Build the hardware:** convert the trained network to Verilog, either generated from Python with the weights as constants or through [hls4ml](https://github.com/fastmachinelearning/hls4ml). Check it bit for bit against an integer-only reference model in Verilator and Icarus Verilog.
5. **Measure:** synthesize the design to get resource use and latency. Optionally, run it on an FPGA board (PYNQ-Z2, Arty A7, or a Lattice ECP5/iCE40 board) and confirm the latency there.

The core target is distance 3 (24 detection-event inputs). Distance 5 and streaming decoding are stretch goals.

## Baseline

PyMatching's logical error rate (the accuracy target for the NN) for the rotated surface code under SI1000 noise, with as many rounds as the code distance. Here p is the two-qubit gate error; today's superconducting chips sit at about p = 0.15–0.3%. The d=3 and d=5 curves cross at p ≈ 0.48%, inside the 0.3–0.5% threshold reported for this noise model. Data: [`results/si1000/baseline.csv`](results/si1000/baseline.csv); the uniform-noise version is in [`results/uniform/`](results/uniform/).

![PyMatching logical error rate vs. SI1000 noise strength, d = 3 and 5](results/si1000/baseline_ler.png)

## Float NN decoder (d = 3)

Small MLPs trained on fresh Stim samples, scored against PyMatching on the same test shots, under SI1000 noise. 19 of the 24 models in the sweep match or beat PyMatching across the target range, p = 0.05–0.3%:

- **Smallest that matches PyMatching:** 1 hidden layer of 32 units, 833 parameters. Its logical error rate is 0.92–1.01× PyMatching's. It has no margin at the top of the range, so Phase 3 starts from it plus two larger models with at least a 5% margin: 2 and 3 hidden layers of 32 units (1,889 and 2,945 parameters).
- **Best:** 3 hidden layers of 128 units, 36,353 parameters, at 0.77–0.86× PyMatching's error rate. That matches a lookup table over all 2^24 possible inputs built from 10^8 shots per p. A table that size wouldn't fit in the on-chip memory of the target FPGAs.

![NN logical error rate vs. p, and relative to PyMatching, SI1000 noise](results/si1000/nn_float_ler.png)

Accuracy vs. size for all 24 models in the sweep. Data: [`results/si1000/nn_float_models.csv`](results/si1000/nn_float_models.csv); the uniform-noise sweep is in [`results/uniform/`](results/uniform/).

![LER relative to PyMatching vs. parameter count, SI1000 noise](results/si1000/nn_float_size.png)

## Toolchain

| Stage | Tools |
|---|---|
| Simulation and baseline | Stim, PyMatching, Sinter |
| Training | PyTorch, Brevitas (quantization-aware training) |
| RTL | Python Verilog generator, or hls4ml with Vitis HLS |
| Verification | Verilator, Icarus Verilog, cocotb |
| Synthesis | Yosys (on macOS), Vivado (Linux/Windows only) |

Everything up to synthesis estimates runs on macOS. Vivado and Vitis HLS need an x86 Linux or Windows machine.

## Setup

The Python environment is managed with [uv](https://docs.astral.sh/uv/) and pinned to Python 3.13:

```sh
uv sync                                  # create .venv from uv.lock
uv run pytest                            # run the tests (what CI runs)
uv run scripts/baseline_sweep.py         # PyMatching baseline: results/si1000/baseline.* (~20 s)
uv run scripts/nn_float_sweep.py         # train and score the 24 NN models: results/si1000/nn_float* (~10 min)
uv run scripts/reference_decoders.py     # correlated-matching and lookup-table tables (docs/PLAN.md §2)
uv run python -m qecdec.reference        # re-measure the reference counts the tests use
uv run reference/baseline_numbers.py     # the uniform-noise reference table in docs/PLAN.md §2
```

Add `--noise uniform` to the three scripts for the uniform-noise comparison, written to `results/uniform/`.

System tools, not managed by uv: `brew install gcc verilator icarus-verilog yosys openfpgaloader`.

To check the whole toolchain (Verilator, Icarus, Yosys, openFPGALoader, PyTorch, hls4ml), run the smoke tests:

```sh
smoke/run_all.sh
```

### macOS and hls4ml

hls4ml's C++ emulation doesn't compile with Apple clang. Put the repo's `g++` shim first on `PATH` when running hls4ml, so it uses Homebrew GCC:

```sh
PATH="$PWD/tools/macos:$PATH" uv run python your_script.py
```

The shim runs the newest Homebrew `g++-<N>`, so it keeps working after GCC upgrades.
