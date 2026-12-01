# Hardwired QEC Decoder

A small neural-network decoder for the surface code, compiled into fixed-function FPGA logic.

The network's weights are constants built into the circuit. There's no weight memory and no processor. Detection events go in, and a "logical flip / no flip" bit comes out a fixed number of clock cycles later. The goal is to match a standard matching decoder (PyMatching) on accuracy, with tens of nanoseconds of latency instead of software timescales.

> **Status:** Phase 0 (setup). The Python environment and a baseline reference script exist; there's no decoder code yet. See [docs/PLAN.md](docs/PLAN.md) for the full plan.

## Approach

1. **Simulate:** generate syndrome data for the rotated surface code under circuit-level noise with [Stim](https://github.com/quantumlib/Stim).
2. **Baseline:** decode the same data with [PyMatching](https://github.com/oscarhiggott/PyMatching) to get the accuracy target.
3. **Train:** train a small MLP in PyTorch, then quantize and prune it so it's cheap in hardware.
4. **Build the hardware:** convert the trained network to Verilog, either generated from Python with the weights as constants or through [hls4ml](https://github.com/fastmachinelearning/hls4ml). Check it bit for bit against an integer-only reference model in Verilator and Icarus Verilog.
5. **Measure:** synthesize the design to get resource use and latency. Optionally, run it on an FPGA board (PYNQ-Z2, Arty A7, or a Lattice ECP5/iCE40 board) and confirm the latency there.

The core target is distance 3 (24 detection-event inputs). Distance 5 and streaming decoding are stretch goals.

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
uv run reference/baseline_numbers.py     # regenerate the baseline table in docs/PLAN.md
```

System tools, not managed by uv: `brew install gcc verilator icarus-verilog yosys openfpgaloader`.

### macOS and hls4ml

hls4ml's C++ emulation doesn't compile with Apple clang. Point `g++` at Homebrew GCC when running hls4ml:

```sh
mkdir -p .tools/bin && ln -sf "$(brew --prefix)/bin/g++-15" .tools/bin/g++   # once per machine
PATH="$PWD/.tools/bin:$PATH" uv run python your_script.py
```
