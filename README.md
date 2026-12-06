# Hardwired QEC Decoder

[![CI](https://github.com/sewardwi/hardwired-qec-decoder/actions/workflows/ci.yml/badge.svg)](https://github.com/sewardwi/hardwired-qec-decoder/actions/workflows/ci.yml)

A small neural-network decoder for the surface code, compiled into fixed-function FPGA logic.

The network's weights are constants built into the circuit. There's no weight memory and no processor. Detection events go in, and a "logical flip / no flip" bit comes out a fixed number of clock cycles later. The goal is to match a standard matching decoder (PyMatching) on accuracy, with tens of nanoseconds of latency instead of software timescales.

> **Status:** Phase 1 (simulation and baseline) is done. The Stim simulation, the PyMatching baseline, and the evaluation code are in [`qecdec/`](qecdec/), with tests in [`tests/`](tests/) that run in CI on every push and pull request. The baseline reproduces the reference numbers (below). The NN decoder (Phase 2) is next. See [docs/PLAN.md](docs/PLAN.md) for the full plan.

## Approach

1. **Simulate:** generate syndrome data for the rotated surface code under circuit-level noise with [Stim](https://github.com/quantumlib/Stim).
2. **Baseline:** decode the same data with [PyMatching](https://github.com/oscarhiggott/PyMatching) to get the accuracy target.
3. **Train:** train a small MLP in PyTorch, then quantize and prune it so it's cheap in hardware.
4. **Build the hardware:** convert the trained network to Verilog, either generated from Python with the weights as constants or through [hls4ml](https://github.com/fastmachinelearning/hls4ml). Check it bit for bit against an integer-only reference model in Verilator and Icarus Verilog.
5. **Measure:** synthesize the design to get resource use and latency. Optionally, run it on an FPGA board (PYNQ-Z2, Arty A7, or a Lattice ECP5/iCE40 board) and confirm the latency there.

The core target is distance 3 (24 detection-event inputs). Distance 5 and streaming decoding are stretch goals.

## Baseline

PyMatching's logical error rate (the accuracy target for the NN) for the rotated surface code under circuit-level noise, with as many rounds as the code distance. The d=3 and d=5 curves cross at p ≈ 0.6%, the threshold behavior expected for this noise model. Data: [`results/baseline.csv`](results/baseline.csv).

![PyMatching logical error rate vs. physical error rate, d = 3 and 5](results/baseline_ler.png)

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
uv run scripts/baseline_sweep.py         # regenerate results/baseline.{csv,json} and the plot
uv run reference/baseline_numbers.py     # regenerate the reference table in docs/PLAN.md
```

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
