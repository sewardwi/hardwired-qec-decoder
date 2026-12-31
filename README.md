# Hardwired QEC Decoder

[![CI](https://github.com/sewardwi/hardwired-qec-decoder/actions/workflows/ci.yml/badge.svg)](https://github.com/sewardwi/hardwired-qec-decoder/actions/workflows/ci.yml)

A small neural-network decoder for the surface code, compiled into fixed-function FPGA logic.

The network's weights are constants built into the circuit. There's no weight memory and no processor. Detection events go in, and a "logical flip / no flip" bit comes out a fixed number of clock cycles later. The goal is to match a standard matching decoder (PyMatching) on accuracy, with tens of nanoseconds of latency instead of software timescales.

> **Status:** Phases 1–3 and the generated-Verilog half of Phase 4 are done, all at d=3 under hardware-realistic noise:
> - the simulation and PyMatching baseline;
> - a float NN decoder that matches or beats PyMatching;
> - a quantized, pruned version that still matches PyMatching, plus its integer reference model;
> - Verilog generated from that model, which matches it bit for bit on all 2^24 possible inputs, with Yosys resource estimates.
>
> The code is in [`qecdec/`](qecdec/) and [`hw/`](hw/), with tests in [`tests/`](tests/) that run in CI on every push and pull request. Next: the clock speed (place and route), and the hls4ml comparison. See [docs/PLAN.md](docs/PLAN.md) for the full plan.

## Approach

1. **Simulate:** generate syndrome data for the rotated surface code with [Stim](https://github.com/quantumlib/Stim), modeled on superconducting chips like Google's Willow:
   - **SI1000 noise**, a standard superconducting-inspired model in which measurement fails 5× as often as a two-qubit gate and qubits pick up errors while waiting for slow measurements
   - **CZ as the native two-qubit gate**, as on Willow
   - **qubit-to-qubit variation:** each qubit and gate gets its own error rate, spread as Willow's are

   Simpler models (SI1000 with CX gates, and uniform noise where every operation fails equally often) are kept as comparisons.
2. **Baseline:** decode the same data with [PyMatching](https://github.com/oscarhiggott/PyMatching) to get the accuracy target.
3. **Train:** train a small MLP in PyTorch, then quantize and prune it so it's cheap in hardware.
4. **Build the hardware:** convert the trained network to Verilog, either generated from Python with the weights as constants or through [hls4ml](https://github.com/fastmachinelearning/hls4ml). Check it bit for bit against an integer-only reference model in Verilator and Icarus Verilog.
5. **Measure:** synthesize the design to get resource use and latency. Optionally, run it on an FPGA board (PYNQ-Z2, Arty A7, or a Lattice ECP5/iCE40 board) and confirm the latency there.

The core target is distance 3 (24 detection-event inputs). Distance 5 and streaming decoding are stretch goals.

## Baseline

PyMatching's logical error rate (the accuracy target for the NN) for the rotated surface code, with as many rounds as the code distance, under the default model: SI1000 noise, CZ gates and qubit-to-qubit variation. Here p is the two-qubit gate error; today's superconducting chips sit at about p = 0.15–0.3%. The d=3 and d=5 curves cross at p ≈ 0.56%. That's a little above the 0.3–0.5% threshold reported for SI1000, because with variation d=3 and d=5 are two different simulated chips and the d=3 one drew harsher error rates. Data: [`results/si1000-cz-var/baseline.csv`](results/si1000-cz-var/baseline.csv); the other noise models are in their own folders under [`results/`](results/).

![PyMatching logical error rate vs. SI1000 noise strength, d = 3 and 5](results/si1000-cz-var/baseline_ler.png)

## Float NN decoder (d = 3)

Small MLPs trained on fresh Stim samples, scored against PyMatching on the same test shots, under the default noise model. 18 of the 24 models in the sweep match or beat PyMatching across the target range, p = 0.05–0.3%:

- **Smallest that matches PyMatching:** 3 hidden layers of 16 units, 961 parameters. Its logical error rate is 0.92–0.99× PyMatching's. Its margin at the top of the range is small, so Phase 3 starts from it plus two larger models with at least a 5% margin: 2 and 3 hidden layers of 32 units (1,889 and 2,945 parameters).
- **Best:** 3 hidden layers of 128 units, 36,353 parameters, at 0.82–0.87× PyMatching's error rate. That matches a lookup table over all 2^24 possible inputs built from 10^8 shots per p. A table that size wouldn't fit in the on-chip memory of the target FPGAs.

![NN logical error rate vs. p, and relative to PyMatching, default noise model](results/si1000-cz-var/nn_float_ler.png)

Accuracy vs. size for all 24 models in the sweep. Data: [`results/si1000-cz-var/nn_float_models.csv`](results/si1000-cz-var/nn_float_models.csv); the sweeps for the other noise models are in their own folders under [`results/`](results/).

![LER relative to PyMatching vs. parameter count, default noise model](results/si1000-cz-var/nn_float_size.png)

## Quantized decoder (d = 3)

The float models from the previous section, retrained with 2–8-bit weights and activations (quantization-aware training with Brevitas) and pruned to 50–90% zero weights. 492 models were trained, each scored with its integer reference model on the same test shots as PyMatching.

**Chosen model:** 3 hidden layers of 32 units, 4-bit weights and 3-bit activations, with 70% of its weights pruned. It's the cheapest model that matches PyMatching, with cost measured in bit operations (nonzero weights × weight bits × input bits), which track the synthesized size closely.
- **Size:** 857 nonzero 4-bit weights, with accumulators at most 11 bits wide.
- **Accuracy:** its logical error rate is 0.95–1.01× PyMatching's across the target range, on the test shots and again on fresh shots.
- **Cost:** quantizing and pruning used up the float model's margin: its error rate is 10–13% above the float version's.
- **No penalty, at 3.5× the bit operations (3.1× the LUTs):** 3 hidden layers of 16 units with 8-bit weights, unpruned, matches its float version within error bars.
- **At the operating point it ties PyMatching.** At p = 0.2–0.3%, where today's chips sit, it's 0.98–1.01× PyMatching; its 3–5% advantage is at lower p. The next section has what the models that beat PyMatching there cost in hardware.

![LER relative to PyMatching vs. bit operations for every quantized and pruned model](results/si1000-cz-var/quant/quant_pareto.png)

The chosen model's integer reference model ([`qecdec/golden.py`](qecdec/golden.py)) is the spec for the hardware. It agrees with the Brevitas model on 10^6 Stim shots and on all 2^24 possible inputs. Its integer weights, QONNX export and `$readmemh` test vectors are in [`results/si1000-cz-var/golden/`](results/si1000-cz-var/golden/). Data for every model: [`results/si1000-cz-var/quant/quant_models.csv`](results/si1000-cz-var/quant/quant_models.csv).

## Hardware (d = 3)

[`hw/gen_rtl.py`](hw/gen_rtl.py) turns the integer reference model into Verilog with the weights built in as constants:
- **No multipliers:** each input bit switches a constant into a sum, and each product of an activation and a 4-bit weight is at most two shifted copies of the activation.
- **No wasted logic:** every sum is exactly as wide as its range, and units that are constant or unused are removed.
- **Pipelined:** one register per layer, so a new syndrome can go in every clock cycle and its answer comes out 5 cycles later.

The chosen model's Verilog is [`hw/rtl/qec_decoder.v`](hw/rtl/qec_decoder.v). It passes these checks:
- `verilator --lint-only -Wall` reports nothing;
- its output matches the reference model's on all 16,777,216 possible inputs, in Verilator;
- a 2-million-cycle random stream with gaps and resets, checking every cycle;
- an Icarus Verilog testbench that also checks each output's latency.

Yosys's estimates, before place and route:

| Target | LUTs | Flip-flops | DSPs | Fits on |
|---|---|---|---|---|
| Artix-7 (`synth_xilinx`) | 4,862 | 297 | 0 | Arty A7-35T (23%), PYNQ-Z2 (9%) |
| ECP5 (`synth_ecp5`) | 5,836 LUT4 | 297 | 0 | ECP5-25F (29%) and up |
| iCE40 (`synth_ice40`) | 6,003 LUT4 | 297 | 0 | iCE40 HX8K (78%), near the ~80% rule of thumb for routing |

The clock speed isn't measured yet: that needs place and route (nextpnr or Vivado).

**Every model Phase 3 keeps was also generated, checked on all 2^24 inputs, and synthesized.**
- **Phase 3's first cost estimate was a poor guide to real LUTs,** because it ignored activation width. Bit operations predict LUTs much better (R² 0.99 vs. 0.92).
- **Phase 3 now picks models by bit operations.** That changed the chosen model to one with 3-bit activations instead of 4. It's 18% smaller (4,862 LUTs vs. 5,960) and as accurate.
- **Beating PyMatching costs more.** Models that beat it by about 5% at p = 0.2–0.3% need 13,020 LUTs, 2.7× the chosen model; by 6–8%, 16,261 LUTs. Both still fit on an Arty A7-35T. Which one becomes the headline is open ([docs/PLAN.md](docs/PLAN.md), Phase 4).

![Accuracy vs. synthesized LUTs for every model Phase 3 kept, and LUTs vs. two cost estimates](results/si1000-cz-var/rtl/rtl_cost.png)

Data: [`results/si1000-cz-var/rtl/rtl_designs.csv`](results/si1000-cz-var/rtl/rtl_designs.csv).

## Toolchain

| Stage | Tools |
|---|---|
| Simulation and baseline | Stim, PyMatching, Sinter |
| Training | PyTorch, Brevitas (quantization-aware training) |
| RTL | Python Verilog generator, or hls4ml with Vitis HLS |
| Verification | Verilator (C++ testbench), Icarus Verilog |
| Synthesis | Yosys (on macOS), Vivado (Linux/Windows only) |

Everything up to synthesis estimates runs on macOS. Vivado and Vitis HLS need an x86 Linux or Windows machine.

## Setup

The Python environment is managed with [uv](https://docs.astral.sh/uv/) and pinned to Python 3.13:

```sh
uv sync                                  # create .venv from uv.lock
uv run pytest                            # run the tests (what CI runs)
uv run scripts/baseline_sweep.py         # PyMatching baseline: results/si1000-cz-var/baseline.* (~20 s)
uv run scripts/nn_float_sweep.py         # train and score the 24 NN models: results/si1000-cz-var/nn_float* (~10 min)
uv run scripts/reference_decoders.py     # correlated-matching and lookup-table tables (docs/PLAN.md §2)
uv run scripts/quant_sweep.py            # quantize and prune them: results/si1000-cz-var/quant/ (~75 min)
uv run scripts/golden_check.py           # check and export the chosen model: results/si1000-cz-var/golden/ (~1 min)
uv run hw/gen_rtl.py                     # generate its Verilog: hw/rtl/qec_decoder.v
uv run scripts/rtl_check.py              # verify and synthesize the RTL: results/si1000-cz-var/rtl/ (~2.5 h; minutes when cached)
uv run python -m qecdec.reference        # re-measure the reference counts the tests use
uv run reference/baseline_numbers.py     # the uniform-noise reference table in docs/PLAN.md §2
```

Add `--noise si1000-cz`, `--noise si1000` or `--noise uniform` to the first three scripts for the comparison models, each written to `results/<noise>/`. Phase 3 has only been run for the default model.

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
