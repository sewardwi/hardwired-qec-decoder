# Hardwired QEC Decoder — Project Plan

## 1. Goal

Build a small neural-network decoder for the rotated surface code, train it on syndrome data simulated with Stim, and compile the trained network into fixed-function digital logic. "Hardwired" means the weights are constants built into the circuit. There is no weight memory, no processor, and no instruction stream: detection events go in, and a "logical flip / no flip" bit comes out a fixed number of clock cycles later.

The project should end with three results:

1. **Accuracy:** logical error rate (LER) vs. physical error rate *p* for the float NN, the quantized NN (bit-exact to the hardware), and a standard matching decoder (PyMatching).
2. **Cost:** LER vs. hardware cost (LUTs/FFs/DSPs) across model sizes and bit widths.
3. **Speed:** latency in cycles and in ns at the achieved clock rate, plus throughput (decodes per cycle) and resource usage.

### Scope

| | Core | Stretch |
|---|---|---|
| Code | Rotated surface code, distance 3, memory-Z, 3 rounds | Distance 5 |
| Noise | SI1000, superconducting-inspired circuit-level noise, on a CZ-native circuit with qubit-to-qubit variation (§2); uniform depolarizing noise as a comparison | Crosstalk, leakage, real device data (Google's published surface-code data) |
| Decoding | Block decoding: one decision per experiment | Streaming / sliding-window decoding |
| Model | Quantized, pruned MLP | CNN, binarized/ternary nets, LogicNets-style LUT mapping |
| Hardware | RTL that matches the software model bit for bit in Verilator/Icarus, with synthesis estimates | Placed and routed on an FPGA, latency measured on the board |

**Non-goals:** beating state-of-the-art decoders, connecting to real qubit control hardware, transformer decoders (AlphaQubit-style models are far too large for this hardware).

---

## 2. Why this is interesting

- **The latency budget is real.** Superconducting qubits run a syndrome round about every 1 µs. If the decoder is slower than the syndrome rate, a backlog builds up. FPGA logic gives a fixed latency of tens of nanoseconds with no variation. Software decoders are fast on average, but their latency varies and the data has to travel to and from the CPU.
- **A lookup table doesn't scale.** At distance 3 with 3 noisy rounds there are 24 detection-event bits, so a full table needs 2^24 ≈ 16.7M entries. Even at one bit per entry that's 16.8 Mbit, about 3.4× the on-chip block RAM of the largest board considered (4.9 Mbit on the PYNQ-Z2 and Arty A7-100T). A table of only the common inputs is smaller, but it then needs a second decoder for the rest. At distance 5 with 5 rounds there are 120 bits, and a table is impossible. A neural network acts as a compressed version of that table.
- **The hardware is cheaper than it looks.** The inputs are binary, so the first layer needs no multipliers: each neuron just adds the weights of the detectors that fired. Multiplying by a low-bit constant weight becomes shift-and-add, and weights pruned to zero take no logic at all.

### Noise model: SI1000 (decided 2026-12-06)

Phases 1 and 2 first used **uniform** circuit-level noise: every gate, reset, measurement and idle step fails with the same probability *p*. Real hardware isn't uniform. Google's Willow error-correction chip reports a CZ (two-qubit gate) error of 0.33% ± 0.18% but a measurement error of 0.77% ± 0.21%, and measurement and reset take far longer than gates, so idle qubits pick up errors while they wait. The project therefore uses **SI1000** ("superconducting-inspired", from Gidney, Newman, Fowler and Broughton, "A Fault-Tolerant Honeycomb Memory", 2021, Table 1), the standard benchmark model for superconducting hardware. It has one parameter, *p*, the two-qubit gate error, and fixes the other rates relative to it:

| Operation | Noise (Stim channel) |
|---|---|
| Two-qubit gate | `DEPOLARIZE2(p)` after it |
| Single-qubit gate | `DEPOLARIZE1(p/10)` after it |
| Measurement | `X_ERROR(5p)` before it, which flips the result |
| Reset | `X_ERROR(2p)` after it |
| Idle (not used in a layer) | `DEPOLARIZE1(p/10)` |
| Not measured or reset, in a layer that measures or resets other qubits ("resonator idle") | `DEPOLARIZE1(2p)`, on top of the idle noise |

At p = 0.15%, measurement error is 0.75%, close to Willow's; at p = 0.3%, the gate error is. So today's superconducting hardware sits at roughly p = 0.15–0.3%, and better future hardware lower. Under SI1000 the surface-code threshold is 0.3–0.5% (the paper's estimate); here the d=3 and d=5 curves cross at about 0.49%.

`qecdec.sim.make_circuit(..., noise="si1000")` (the default) adds this noise, moment by moment, to Stim's noiseless `rotated_memory_z` circuit; `noise="uniform"` gives the original model. Two simplifications: Stim's circuit uses CX as its two-qubit gate, treated as native here (on CZ-native hardware each CX also needs two Hadamards, whose p/10 noise isn't modeled), and only the memory experiment's Z-basis measurements and resets are supported. Checks:
- `tests/test_sim.py` re-derives the rules for every qubit in every moment of the d=3 and d=5 circuits; a deliberately broken rule (resonator idle at 3p) fails it.
- The noiseless part of the circuit is unchanged, and the DEM decomposes for matching.
- The uniform model still reproduces the reference counts below exactly.

**Reference numbers, SI1000** (PyMatching, 10^6 shots, seed 1; regenerate with `uv run python -m qecdec.reference`, counts in `qecdec/reference.py`):

| d | p | Detectors (NN inputs) | PyMatching LER (per shot) | Shots with zero detection events |
|---|---|---|---|---|
| 3 | 0.1% | 24 | 2.53e-3 | 70.7% |
| 3 | 0.2% | 24 | 9.50e-3 | 49.9% |
| 3 | 0.3% | 24 | 2.04e-2 | 35.3% |
| 3 | 0.5% | 24 | 5.13e-2 | 17.7% |
| 5 | 0.1% | 120 | 5.37e-4 | 19.2% |
| 5 | 0.2% | 120 | 4.14e-3 | 3.7% |
| 5 | 0.3% | 120 | 1.31e-2 | 0.7% |
| 5 | 0.5% | 120 | 5.28e-2 | 0.03% |

At the same *p*, SI1000 is much harsher than uniform noise (at d=3 and p = 0.1%, the LER is 3.2× higher), mostly because measurements fail at 5p.

### Circuit: CZ gates and qubit-to-qubit variation (added 2026-12-20)

Two more steps toward real hardware. The default model is now `si1000-cz-var`; the intermediate `si1000-cz` and the Phase 2 `si1000` (CX gates) are kept, so each step's effect can be measured on its own.

- **CZ-native circuit.** Willow's native two-qubit gate is CZ, but Stim's circuit uses CX. `qecdec.sim.cz_native` rewrites each CX(c, t) as H(t)·CZ(c, t)·H(t). Hadamards are deferred until their qubit is next used, so pairs on a qubit that sits idle in between cancel. `tests/test_sim.py` proves the result equivalent: the two circuits have exactly the same stabilizer flows (Stim's `has_all_flows`), and a circuit with one Hadamard layer removed fails the check. The CZ circuit is longer, with more single-qubit gates (each with p/10 noise) and more idle time: at d=3, 31 layers instead of 22 and 106 Hadamards instead of 24 (d=5: 51 layers, 506 Hadamards). Hand-scheduled CZ circuits like Google's reorder the gates to need fewer Hadamard layers, so this is a conservative version.
- **Qubit-to-qubit variation.** On a real chip every qubit and gate differs. `qecdec.sim.Variation` gives each gate pair and qubit its own multiplier on its SI1000 rate, drawn once from a log-normal distribution with mean 1. The spreads (standard deviation ÷ mean) are read off Google's Willow spec sheet for its error-correction chip, assuming the "±" there is the spread across qubits: 0.55 for two-qubit gates (CZ error 0.33% ± 0.18%), 0.27 for measurement and reset (0.77% ± 0.21%), and 0.19 for each qubit's idle and single-qubit gate noise (T1 68 ± 13 µs). The multipliers depend only on a fixed seed and the qubit indices, so it's one simulated chip at every p. Decoders are built from the circuit's own detector error model, so PyMatching knows the true per-qubit rates, like a perfectly calibrated decoder. Because d=3 and d=5 use different qubits, they're effectively two different chips.

PyMatching's LER for the three SI1000 circuits (10^6 shots, seed 1; counts in `qecdec/reference.py`), with the change from the CX circuit:

| d | p | CX (`si1000`) | CZ (`si1000-cz`) | CZ + variation (`si1000-cz-var`) |
|---|---|---|---|---|
| 3 | 0.1% | 2.53e-3 | 2.69e-3 (+7%) | 3.11e-3 (+23%) |
| 3 | 0.2% | 9.50e-3 | 1.03e-2 (+8%) | 1.21e-2 (+27%) |
| 3 | 0.3% | 2.04e-2 | 2.21e-2 (+8%) | 2.57e-2 (+26%) |
| 3 | 0.5% | 5.13e-2 | 5.53e-2 (+8%) | 6.35e-2 (+24%) |
| 5 | 0.1% | 5.37e-4 | 6.55e-4 (+22%) | 6.34e-4 (+18%) |
| 5 | 0.2% | 4.14e-3 | 4.91e-3 (+19%) | 4.69e-3 (+13%) |
| 5 | 0.3% | 1.31e-2 | 1.52e-2 (+16%) | 1.50e-2 (+14%) |
| 5 | 0.5% | 5.28e-2 | 6.03e-2 (+14%) | 5.92e-2 (+12%) |

CZ gates cost 7–8% at d=3 and 14–22% at d=5. Variation costs another 15–17% at d=3, where a few bad gate pairs dominate, but nothing significant at d=5, whose simulated chip drew milder rates. A different seed would give a different chip.

### Reference numbers, uniform noise (measured)

Measured on this Mac with Stim 1.16.0 and PyMatching 2.4.0: `rotated_memory_z`, rounds = distance, all four noise knobs set to *p*, 10^6 shots, seed 1. To regenerate, run `uv run reference/baseline_numbers.py` ([script](../reference/baseline_numbers.py)), or without uv, install the pinned versions in [`requirements.txt`](../requirements.txt) first. The error rates and zero-event fractions are identical on Python 3.14 and in the project's Python 3.13 environment; only the timings vary.

| d | p | Detectors (NN inputs) | PyMatching LER (per shot) | Shots with zero detection events | PyMatching batch throughput |
|---|---|---|---|---|---|
| 3 | 0.1% | 24 | 7.8e-4 | 84% | 0.05 µs/shot |
| 3 | 0.3% | 24 | 6.5e-3 | 60% | 0.12 µs/shot |
| 3 | 0.5% | 24 | 1.7e-2 | 43% | 0.20 µs/shot |
| 3 | 1.0% | 24 | 5.9e-2 | 18% | 0.42 µs/shot |
| 5 | 0.1% | 120 | 1.3e-4 | 42% | 0.31 µs/shot |
| 5 | 0.3% | 120 | 3.2e-3 | 8% | 0.95 µs/shot |
| 5 | 0.5% | 120 | 1.4e-2 | 1% | 1.74 µs/shot |
| 5 | 1.0% | 120 | 8.4e-2 | 0% | 4.10 µs/shot |

The d=3 and d=5 curves cross between 0.5% and 1%, which is the expected circuit-level threshold behavior. The throughput column is the time per shot when decoding a large batch, *not* the latency of decoding a single shot. Phase 1 reproduces it: every point agrees within error bars (|z| ≤ 2.2), and the curves cross at p ≈ 0.62% ([`results/uniform/baseline.csv`](../results/uniform/baseline.csv), [plot](../results/uniform/baseline_ler.png)).

### Headroom above PyMatching (measured)

Two more reference decoders, for each noise model, with the same circuits and package versions as the tables above. To regenerate, run `uv run scripts/reference_decoders.py` for SI1000, or add `--noise uniform` (about 30 s each once the lookup tables are cached; data in `results/<noise>/reference_decoders.csv`).

**Correlated matching** is PyMatching with `enable_correlations=True`. It uses the correlations between X- and Z-type detection events that plain matching ignores. Both decoders saw the same shots: seed 7, with enough shots for about 3,000 plain-matching failures at the reference LER, capped at 5×10^6. A positive paired z means correlated matching is better.

| Noise | d | p | Plain LER | Correlated LER | Correlated ÷ plain | Paired z |
|---|---|---|---|---|---|---|
| SI1000 | 3 | 0.1% | 2.54e-3 | 2.64e-3 | 1.04 | −2.8 |
| SI1000 | 3 | 0.2% | 9.55e-3 | 8.99e-3 | 0.94 | +5.2 |
| SI1000 | 3 | 0.3% | 2.03e-2 | 1.90e-2 | 0.94 | +6.2 |
| SI1000 | 3 | 0.5% | 5.24e-2 | 4.97e-2 | 0.95 | +5.4 |
| SI1000 | 5 | 0.1% | 5.27e-4 | 3.69e-4 | 0.70 | +18.5 |
| SI1000 | 5 | 0.2% | 4.14e-3 | 3.09e-3 | 0.75 | +17.7 |
| SI1000 | 5 | 0.3% | 1.32e-2 | 9.95e-3 | 0.75 | +17.5 |
| SI1000 | 5 | 0.5% | 5.28e-2 | 4.53e-2 | 0.86 | +10.6 |
| uniform | 3 | 0.1% | 7.66e-4 | 1.12e-3 | 1.46 | −25.0 |
| uniform | 3 | 0.3% | 6.56e-3 | 6.91e-3 | 1.05 | −4.1 |
| uniform | 3 | 0.5% | 1.69e-2 | 1.63e-2 | 0.96 | +3.2 |
| uniform | 3 | 1.0% | 6.03e-2 | 5.92e-2 | 0.98 | +1.7 |
| uniform | 5 | 0.1% | 1.32e-4 | 1.09e-4 | 0.83 | +4.6 |
| uniform | 5 | 0.3% | 3.39e-3 | 2.41e-3 | 0.71 | +18.8 |
| uniform | 5 | 0.5% | 1.40e-2 | 1.10e-2 | 0.79 | +14.0 |
| uniform | 5 | 1.0% | 8.51e-2 | 7.50e-2 | 0.88 | +8.7 |

At d=5, correlated matching is 14–30% better than plain matching under SI1000 (12–29% under uniform noise), so it's the extra reference for d=5. At d=3 its effect is small and depends on the noise model: about 6% better under SI1000 for p ≥ 0.2% (no significant difference at 0.1%), but *worse* under uniform noise at p ≤ 0.3%. Why it hurts there hasn't been investigated. Plain PyMatching, the standard decoder, stays the d=3 target; the Phase 3 candidates with margin (Phase 2) also come in at or below correlated matching. In software it's 2–3× slower than plain matching.

**Lookup table (d=3 only).** For each *p*, sample 10^8 shots from the detector error model and map each of the 2^24 possible inputs to the observable value seen most often with it. Inputs never seen in training go to plain PyMatching instead. The table and PyMatching are scored on Phase 2's fixed test sets (`qecdec.data.fixed_shots`), which are independent of the table's training shots.

| Noise | p | Test shots | PyMatching LER | Lookup-table LER | Lower by | Paired z | Shots the table answers itself |
|---|---|---|---|---|---|---|---|
| SI1000 | 0.05% | 8,000,000 | 6.39e-4 | 5.03e-4 | 21.2% | +23.5 | 99.99% |
| SI1000 | 0.1% | 2,000,000 | 2.50e-3 | 1.97e-3 | 21.3% | +23.8 | 99.96% |
| SI1000 | 0.15% | 1,000,000 | 5.54e-3 | 4.54e-3 | 18.2% | +21.6 | 99.93% |
| SI1000 | 0.2% | 600,000 | 9.54e-3 | 7.94e-3 | 16.8% | +20.3 | 99.89% |
| SI1000 | 0.3% | 300,000 | 2.02e-2 | 1.76e-2 | 13.1% | +16.4 | 99.79% |
| SI1000 | 0.5% | 120,000 | 5.03e-2 | 4.56e-2 | 9.3% | +12.0 | 99.49% |
| uniform | 0.1% | 5,000,000 | 7.65e-4 | 6.27e-4 | 18.1% | +17.0 | 99.98% |
| uniform | 0.2% | 2,000,000 | 3.03e-3 | 2.52e-3 | 16.6% | +19.9 | 99.96% |
| uniform | 0.3% | 1,000,000 | 6.53e-3 | 5.52e-3 | 15.5% | +19.3 | 99.92% |
| uniform | 0.5% | 400,000 | 1.69e-2 | 1.47e-2 | 13.0% | +16.7 | 99.82% |
| uniform | 0.7% | 200,000 | 3.15e-2 | 2.80e-2 | 11.3% | +14.3 | 99.69% |
| uniform | 1.0% | 100,000 | 5.75e-2 | 5.21e-2 | 9.4% | +11.1 | 99.45% |

**The CZ-native models** (`uv run scripts/reference_decoders.py`, add `--noise si1000-cz` for the second; data in `results/<noise>/reference_decoders.csv`):
- **Lookup table vs. PyMatching:** 7–18% lower for the default `si1000-cz-var` (paired z 10–22), and 9–21% lower for `si1000-cz`.
- **Correlated matching:** 13–31% better than plain matching at d=5 for both. At d=3 it's 6–8% better at p = 0.2–0.3%, less at 0.5%, with no significant difference at 0.1%.

The table is a real decoder scored on shots it never saw, so its LER is an upper bound on the best achievable LER: an optimal d=3 decoder is at least 9–21% better than PyMatching under SI1000 (9–18% under uniform noise). The bound is loose. The largest Phase 2 NNs match the table under SI1000 (1–2% below it, significant only at the ends of the range) and beat it by 1–2% under uniform noise (paired z 2.8–4.7 at p ≤ 0.5%), most likely because the table estimates each rare input from a handful of training shots, while an NN generalizes across inputs. The method stops at d=3, because d=5 has 2^120 possible inputs.

---

## 3. Toolchain and the macOS problem

This machine is an **Apple Silicon (arm64) Mac**. Vivado and Vitis are x86-64 Linux/Windows only, and AMD offers no ARM build. Most of the project still runs locally:

| Tool | Runs on this Mac? | Used for |
|---|---|---|
| Stim, PyMatching, Sinter | Yes (verified on Python 3.13 and 3.14) | Simulation, baseline decoder, LER sweeps |
| PyTorch, Brevitas | Yes | Training, quantization-aware training |
| hls4ml: conversion + C++ emulation | Yes, **with Homebrew GCC**; Apple clang can't compile it (see below). Verified with hls4ml 1.3.1 | Bit-accurate fixed-point emulation of the HLS model |
| hls4ml: HLS synthesis (Vitis HLS) | **No**: runs on the cloud VM | Generating Verilog/IP, cycle and resource reports |
| Verilator, Icarus Verilog, cocotb | Yes (`brew install verilator icarus-verilog`) | RTL simulation and testbenches |
| Yosys (`synth_xilinx`, `synth_ice40`, `synth_ecp5`) | Yes | Resource estimates without Vivado |
| nextpnr (iCE40 / ECP5), icestorm | Yes (OSS CAD Suite) | Real place-and-route and timing for Lattice parts |
| Vivado (synth / place / route / bitstream) | **No**: runs on the cloud VM | Real timing closure and bitstreams for Xilinx boards |
| openFPGALoader | Yes (`brew install openfpgaloader`) | Loading a bitstream onto an Arty A7 over USB from the Mac |
| Waveform viewer | Yes (Surfer or GTKWave) | Debugging |

**How to run Vivado: decided (2026-11-30).** Vivado and Vitis HLS will run on a cloud x86 Linux VM, set up when Phase 4 Track A starts. The VM spec, tool version, setup steps, Mac ↔ VM workflow and cost rules are in [VIVADO_CLOUD_VM.md](VIVADO_CLOUD_VM.md). Options considered:

1. **Remote x86 Linux machine** (lab machine, spare PC). Not available.
2. **Cloud x86 VM. Chosen.** AMD supports the setup, this project's small builds cost a few dollars of compute, and it keeps the install off the Mac. Stop the VM whenever it's idle.
3. **Rosetta on the Mac:** an x86 Linux container (Docker Desktop / OrbStack), or an ARM Linux VM in UTM that runs x86 programs through Rosetta. It's free and community setups exist, but it's unofficial, can break between Vivado versions, and Vitis HLS under Rosetta is unproven. Fallback only.
4. **Full x86 emulation in UTM.** Too slow to be practical.

The free **Vivado ML Standard** edition covers both the Artix-7 (Arty A7) and the Zynq-7020 (PYNQ-Z2). Bitstreams built on the VM are loaded from the Mac: use `openFPGALoader` for an Arty, or copy the `.bit` and `.hwh` files to a PYNQ-Z2 over the network.

### Python environment, compiler and system tools (verified in Phase 0)

- **System tools** (Homebrew, checked 2026-12-01): GCC 16.2.0, Verilator 5.054, Icarus Verilog 13.0, Yosys 0.71, openFPGALoader 1.2.0. `smoke/run_all.sh` checks that they're all on `PATH` and work (Phase 0, §6).
- **Python 3.13**, pinned in `.python-version` and managed with uv. `uv sync` builds `.venv` from `pyproject.toml` and `uv.lock`. The dependencies are `stim pymatching sinter numpy torch brevitas qonnx onnxoptimizer hls4ml matplotlib`, plus `pytest cocotb` in the dev group.
- **Why 3.13:** on this Mac (macOS 26), the full stack installs on both 3.13 and 3.14, and toy models run through both hls4ml routes on both. hls4ml declares support up to 3.14, but Brevitas and QONNX don't say which versions they're tested on, so the project stays one release behind the newest.
- **hls4ml needs GCC on macOS.** hls4ml's C++ emulation (`compile()` / `predict()`) fails to build with Apple clang: its bundled fixed-point headers (`ap_types`) specialize `std::complex` in a way Apple's C++ standard library (libc++) rejects. Homebrew GCC builds it. hls4ml's build script always calls `g++`, which on a Mac is Apple clang, so for hls4ml runs put the repo's shim first on `PATH`:

  ```sh
  PATH="$PWD/tools/macos:$PATH" uv run python <script>.py
  ```

  `tools/macos/g++` runs the newest Homebrew `g++-<N>` it finds, so it keeps working after GCC upgrades. That has already happened once: Phase 0 started on GCC 15, and the `brew install` step moved it to GCC 16 and removed `g++-15`. hls4ml's emulation builds with GCC 16 as well.
- **hls4ml's ONNX route needs `onnxoptimizer`**, which hls4ml doesn't install on its own. It's in `pyproject.toml`.
- **The QONNX route isn't bit-exact by default.** In the toy test (256 random binary inputs, three runs with different random weights), the largest difference between hls4ml's output with default precision settings (`fixed<16,6>`) and Brevitas's output was 0.03–0.09 per run. The cause hasn't been investigated; Phase 4 Track A has to resolve it. The PyTorch route matched the float model to within about 0.005, as expected from 16-bit fixed point.

---

## 4. Hardware options

Don't buy a board until Phase 4 is done. By then the synthesis reports will show whether the design fits and what its latency is.

| Board | FPGA | Logic | DSPs | Toolchain | Notes |
|---|---|---|---|---|---|
| Arty A7-35T | XC7A35T | 20,800 LUT6 | 90 | Vivado | No CPU, so results come back over UART. Plenty of room for d=3. |
| Arty A7-100T | XC7A100T | 63,400 LUT6 | 240 | Vivado | Room for d=5 experiments. |
| **PYNQ-Z2** | XC7Z020 (Zynq) | 53,200 LUT6 | 220 | Vivado + PYNQ | ARM cores run Linux and Jupyter, so you can drive the board from Python in a browser on the Mac. hls4ml has historically had a `pynq-z2` target (VivadoAccelerator backend); check it's still in the version you install. |
| iCEBreaker (iCE40 UP5K) | iCE40UP5K | 5,280 LUT4 | 8 | Yosys + nextpnr (runs on the Mac) | Cheapest option. A pruned d=3 MLP at 4 bits is a few thousand LUT4s by rough estimate, so it's tight but possibly fits. Check with Yosys before buying. d=5 won't fit. *Phase 4: it doesn't fit; the chosen model is 6,003 LUT4s (114%).* |
| ULX3S (ECP5-85F) or similar | LFE5U-85F | ~84k LUT4 | 156 (18×18) | Yosys + nextpnr (runs on the Mac) | The only option where the **whole flow runs on the Mac**. It only works with Track B (hand-written RTL); hls4ml's output targets Xilinx. |

Xilinx LUT6 counts and Lattice LUT4 counts can't be compared directly.

**Recommendation:** If you get one board, get the **PYNQ-Z2**. It has more logic than the Arty 35T, Python on the board makes large accuracy runs easy, and it has the best hls4ml support. If you never want to touch Linux, get an **ECP5 board** and use Track B only.

---

## 5. Repository layout

```
hardwired-qec-decoder/
├── README.md                 # overview and setup; results + how to reproduce (Phase 6)
├── docs/
│   ├── PLAN.md               # this plan
│   └── VIVADO_CLOUD_VM.md    # running Vivado/Vitis HLS on a cloud VM (Phases 4–5)
├── pyproject.toml            # uv project and dependencies
├── uv.lock                   # exact resolved versions (commit it)
├── .python-version           # 3.13
├── .github/workflows/ci.yml  # tests on every pull request and push to main (Phase 1)
├── requirements.txt          # pinned versions for reference/, for use without uv
├── reference/
│   └── baseline_numbers.py   # regenerates the §2 reference table
├── smoke/                    # Phase 0 toolchain smoke tests; run smoke/run_all.sh
├── tools/macos/g++           # shim: g++ → Homebrew GCC, for hls4ml on macOS (§3)
├── qecdec/                   # Python package
│   ├── sim.py                # Stim circuits: SI1000 (CX or CZ, optional qubit variation) or uniform noise
│   ├── baselines.py          # the shared Decoder interface; PyMatching, correlated matching (d=5), d=3 lookup table
│   ├── data.py               # on-the-fly training batches, fixed test sets
│   ├── models.py             # float MLP + NNDecoder (Phase 2)
│   ├── quant.py              # Brevitas-quantized MLPs, QAT and pruning (Phase 3)
│   ├── train.py              # TrainConfig, training loop, checkpoints
│   ├── evaluate.py           # LER sweeps, error bars, Sinter custom-decoder wrapper
│   ├── reference.py          # reference PyMatching counts, SI1000 and uniform (tests and sweep checks)
│   ├── golden.py             # integer-only reference model (the RTL spec)
│   ├── export.py             # integer weights, test vectors, QONNX
│   ├── rtl.py                # golden model → hardwired Verilog (Track B)
│   └── hwtools.py            # runs Verilator, Icarus and Yosys on the generated RTL
├── hw/
│   ├── gen_rtl.py            # Python → Verilog generator (Track B; the code is qecdec/rtl.py)
│   ├── rtl/                  # generated Verilog: qec_decoder.v for the chosen model (committed)
│   ├── tb/                   # Verilator C++ and Icarus testbenches
│   ├── hls/                  # hls4ml projects (Track A, generated)
│   ├── synth/                # Yosys scripts; Vivado Tcl (non-project mode); constraints
│   └── harness/              # on-board measurement harness (BRAM vectors, counters, UART/AXI)
├── tests/                    # pytest: sim sanity, golden == quantized model, etc.
├── scripts/                  # sweeps and plots: baseline_sweep.py (Phase 1); nn_float_sweep.py,
│                             #   reference_decoders.py (Phase 2); quant_sweep.py, golden_check.py (Phase 3);
│                             #   rtl_check.py (Phase 4)
├── results/<noise>/          # si1000/ and uniform/: CSVs, plots, run records, kept models (small files only)
├── runs/                     # (not committed) trained-model checkpoints, cached by settings
└── .cache/                   # (not committed) built lookup tables
```

Use fixed seeds everywhere and record each run's config next to its results.

---

## 6. Phases

Effort estimates assume part-time work and are rough.

### Phase 0: Setup and smoke tests (2–3 days)

- [x] `git init`; uv project with Python 3.13 pinned and dependencies locked in `uv.lock` (§3).
- [x] `brew install gcc verilator icarus-verilog yosys openfpgaloader` (GCC is needed for hls4ml's C++ emulation). Installed versions are in §3. OSS CAD Suite (nextpnr/icestorm) isn't installed; it's optional and only needed for a Lattice board.
- [x] Smoke tests, in `smoke/`. `smoke/run_all.sh` runs all of them except the Stim one, which is slower:
  - [x] Stim: sample a d=3 circuit, decode it with PyMatching (`reference/baseline_numbers.py`).
  - [x] PyTorch: train a toy model (`smoke/torch_toy.py`). A 24-32-1 MLP learns the parity of 3 of its 24 binary inputs, which a linear model can't. It reaches 100% test accuracy in about 0.5 s on the CPU. MPS (the Apple GPU) is available but not needed at this size.
  - [x] **hls4ml on macOS:** toy models through both routes (PyTorch frontend, and Brevitas → QONNX), then `hls_model.compile()` and `hls_model.predict()` (`smoke/hls4ml_toy.py`). Works with Homebrew GCC (rechecked on GCC 16), not Apple clang. The QONNX route isn't bit-exact by default (§3).
  - [x] Verilator: lint and simulate a toy counter. Icarus: run the same module. `smoke/counter.v` lints clean under `verilator -Wall`. The Verilator C++ testbench (`counter_tb.cpp`) and the Icarus testbench (`counter_tb.v`) apply the same 600-cycle stimulus, and both pass. Both also fail, with a nonzero exit, on a deliberately broken counter. Yosys `synth_xilinx` maps the counter too, and openFPGALoader has board definitions for `arty_a7_35t`, `arty_a7_100t` and `pynq_z2`.
- [x] Decide how you'll get Vivado: a cloud x86 Linux VM, set up at the start of Phase 4 (§3, [VIVADO_CLOUD_VM.md](VIVADO_CLOUD_VM.md)).

**Exit:** all smoke tests pass, and the Linux access plan is decided. **Done (2026-12-01).**

### Phase 1: Simulation and baseline (1 week)

- [x] `sim.py`: `make_circuit(d, rounds, p)` and `sample(circuit, shots, seed)`, returning detection events (bool, shape `[shots, n_det]`) and observable flips:

  ```python
  circuit = stim.Circuit.generated(
      "surface_code:rotated_memory_z", distance=d, rounds=rounds,
      after_clifford_depolarization=p, after_reset_flip_probability=p,
      before_measure_flip_probability=p, before_round_data_depolarization=p)
  dets, obs = circuit.compile_detector_sampler(seed=seed).sample(
      shots, separate_observables=True)
  ```
  Also `detector_error_model(circuit)`, built exactly the way Sinter builds it (`decompose_errors=True, approximate_disjoint_errors=True`; identical to plain `decompose_errors=True` for these circuits), so both evaluation paths decode with the same model. `sample` returns the observable as shape `[shots]`, since there's one observable.
- [x] `baselines.py`: PyMatching built from `circuit.detector_error_model(decompose_errors=True)`. Every decoder shares one interface: a factory builds it from the DEM, and `decode_batch` maps bool `[shots, n_det]` to bool `[shots]`. The Phase 2 NN implements the same interface, so it goes through the same evaluation code.
- [x] `evaluate.py`:
  - LER per shot, with binomial (Wilson) error bars.
  - LER per round: ε = (1 − (1 − 2·P_L)^(1/r)) / 2.
  - Use Sinter for parallel sweeps. Wrap the NN decoder as a custom `sinter.Decoder` later, so every decoder goes through the same evaluation path.
  - **Done as two paths.** `sweep()` runs Sinter, with every decoder (PyMatching included) passed through the `SinterDecoder` adapter. Sinter takes no seed, so sweeps reproduce within error bars, not exactly. `evaluate()` is seeded: it samples one set of shots and decodes it with every decoder, for tests and same-shot comparisons (Phase 2). Also: `two_proportion_z` (comparing LERs across runs and machines), `crossing_point` (threshold estimate), and `shots_for_failures`.
- [x] Budget shots so each data point has about 100 or more logical failures. For example, P_L ≈ 1e-4 needs about 10^6 shots. Stim samples 10^6 d=3 shots in under 0.1 s, so data generation is never the bottleneck. Sinter is fast enough that the sweep defaults to **10,000 failures per point** (±2%), capped at 10^8 shots. The full d=3/d=5 sweep (12 points, up to 9×10^7 shots for d=5 at 0.1%) takes about 15 s on this Mac.
- [x] Reproduce the reference table (§2) and plot LER vs. p for d=3 and d=5: `uv run scripts/baseline_sweep.py --noise uniform`. It writes the CSV, a JSON record of the run (settings, package versions, machine, git commit), and the plot, then checks both exit criteria and exits nonzero if either fails. Result: all 8 shared points agree with §2 (|z| ≤ 2.2), and the curves cross at p ≈ 0.62%.
- [x] **SI1000 baseline** (added 2026-12-06, when the project switched to SI1000 noise, §2). `uv run scripts/baseline_sweep.py` now defaults to SI1000 (about 20 s) and checks against the SI1000 reference counts. Result: all 8 reference points agree (|z| ≤ 1.4), and the d=3 and d=5 curves cross at p ≈ 0.49%, inside the 0.3–0.5% surface-code threshold Gidney et al. report for SI1000 ([`results/si1000/baseline.csv`](../results/si1000/baseline.csv), [plot](../results/si1000/baseline_ler.png)). `tests/test_baselines.py` checks the crossing for both noise models.
- [x] **CZ-native and qubit-variation baselines** (added 2026-12-20, §2 "Circuit"). `uv run scripts/baseline_sweep.py` now defaults to `si1000-cz-var`. Both new models agree with their reference counts (`si1000-cz`: |z| ≤ 1.3; `si1000-cz-var`: |z| ≤ 2.8). The d=3 and d=5 curves cross at p ≈ 0.46% with CZ gates, inside the paper's 0.3–0.5%, and at p ≈ 0.56% with variation. That's expected: there, d=3 and d=5 are different simulated chips, and the d=3 one drew harsher rates, so the check allows 0.3–0.7% ([`results/si1000-cz-var/`](../results/si1000-cz-var/), [`results/si1000-cz/`](../results/si1000-cz/)).
- [x] **Tests and CI.** *Done: 39 tests. The first CI run passed in 25 s, including about 6 s of tests.* Add `tests/` with pytest checks for `sim.py`, `baselines.py` and `evaluate.py`: detector counts, output shapes, and PyMatching's LER against the §2 table. Add a GitHub Actions workflow, `.github/workflows/ci.yml`, that installs uv with the `astral-sh/setup-uv` action and runs `uv sync --locked` and `uv run pytest` on every pull request and every push to `main`.
  - **Compare LERs within error bars, not exactly.** CI runs on x86 Linux, and Stim's seeded samples differ across CPU architectures. The §2 table came from an arm64 Mac.
  - **Use CPU-only PyTorch on Linux.** By default, `torch` on Linux pulls in the multi-GB CUDA build. In `pyproject.toml`, point it at PyTorch's CPU package index for Linux only (a `[tool.uv.sources]` entry with an explicit `pytorch-cpu` index, as in uv's PyTorch guide), and keep the default package on macOS.
  - **Keep the run to a few minutes:** use enough shots for tight error bars, and no more.
  - **Then switch workflows.** Once CI passes, add a GitHub branch rule that requires it before merging into `main`. From then on, work on branches and merge through pull requests. *Done: the "Protect main" ruleset requires a pull request and a passing `pytest` check (from GitHub Actions) before merging, and blocks force pushes and deleting `main`. Repo admins can bypass it.*
  - **Later phases add their own checks:** the golden model vs. the quantized model (Phase 3), and Verilator/Icarus RTL tests (Phase 4; install `verilator` and `iverilog` on the runner with `apt`). hls4ml's C++ emulation works on the Linux runner without the GCC shim, because `g++` there is GCC.
- ~~Optional: a code-capacity lookup-table decoder (perfect measurements) to build intuition.~~ **Dropped (2026-12-05).** With perfect measurements, the d=3 table has only 16 entries, and nothing from it carries over to the 24-input circuit-level problem. A lookup table over the real d=3 inputs is far more useful. It moved to Phase 2 as an accuracy reference (§2, "Headroom above PyMatching").

**Deliverable:** `results/<noise>/baseline_ler.png` and `baseline.csv` (plus `baseline.json`, the run record), for every noise model.
**Exit:** the curves match the reference table, the d=3 and d=5 curves cross between 0.5% and 1%, and CI runs the tests on every pull request. **Done (2026-12-05).**

### Phase 2: Float NN decoder (2 weeks)

Done first under uniform noise (2026-12-05), redone under SI1000 when the project switched noise models (2026-12-06), and redone again under SI1000 on a CZ-native circuit with qubit-to-qubit variation, the current default (2026-12-20, §2 "Circuit"). The default model is the main result; the others are kept as comparisons.

- [x] **Input:** 24 detection-event bits (d=3, r=3) as 0/1 floats. **Output:** one logit for "observable flipped", trained with binary cross-entropy loss. In hardware, the output is just the sign of the logit, so no sigmoid is needed. *Done: `qecdec.models.MLP`. `NNDecoder` runs it behind the shared `Decoder` interface (flip where the logit is positive), so it goes through the same evaluation code as PyMatching.*
- [x] **Data:** generate fresh Stim batches every training step, which gives an effectively infinite dataset with no overfitting. Keep a fixed held-out test set for each *p*, and score PyMatching, the lookup table and the NN on the same shots. *Done: `qecdec.data.TrainStream` draws fresh shots in chunks of 2^20, shuffled across p. `fixed_shots` gives seeded test sets for each noise model (`qecdec.data.EXPERIMENTS`): SI1000 at p = 0.05, 0.1, 0.15, 0.2, 0.3 and 0.5%, uniform at 0.1, 0.2, 0.3, 0.5, 0.7 and 1%, each sized for 3,000–7,000 PyMatching failures. Decoders are compared on the same shots with a paired test (`qecdec.evaluate.paired_z`), which resolves LER differences of about 3%.*
- [x] **Reference decoders** in `baselines.py`, measured in §2 ("Headroom above PyMatching"). *Done: `LookupTableDecoder` (built from samples of the detector error model, cached in `.cache/lut/`) and `CorrelatedMatchingDecoder`. `scripts/reference_decoders.py` regenerates the §2 tables.*
  - **d=3 lookup table, an accuracy reference.** For each *p*, map each of the 2^24 inputs to its most common observable value over 10^8 training shots, with PyMatching as the fallback for inputs not seen in training. Its training shots are independent of the test sets. It's a reference line on the plot, not a hardware candidate: the full table doesn't fit on-chip (§2). It turned out to be a loose ceiling: the largest NNs match it under SI1000 and beat it by 1–2% under uniform noise.
  - **Correlated matching, d=5 only.** PyMatching with `enable_correlations=True`. At d=5 it's 12–30% better than plain matching. At d=3 its effect is small and depends on the noise model (§2), so plain PyMatching stays the d=3 target.
- [x] **Training distribution:** at low *p*, most d=3 shots have no detection events and are trivially "no flip" (84% at uniform p = 0.1%, 84% at SI1000 p = 0.05%). Training only at low *p* wastes most of the compute. Compare two setups:
  - (a) train at a single *p* at the top of the target range: 0.3% for SI1000, 0.5% for uniform noise
  - (b) train on an even mixture of *p* across the test range: 0.05–0.5% for SI1000, 0.1–1% for uniform noise

  In both cases, evaluate across the full range. *Result: (a) is clearly better for the smallest models (SI1000 16×1: 1.14–1.20× PyMatching's LER vs. 1.40–1.42× for the mixture), and within about 1% either way from 1,900 parameters up, even when tested at the lowest p. The one exception is SI1000 32×1, where (b) narrowly meets the target and (a) narrowly misses it. Uniform noise showed the same pattern. Shots at the top of the range are less often trivial, so each one teaches more.*
- [x] **Model sweep:** MLP with hidden widths {16, 32, 64, 128} and depths {1, 2, 3}. Log parameter count and LER for each. *Done: `uv run scripts/nn_float_sweep.py` (SI1000; add `--noise uniform` for the comparison) trains all 24 models (12 sizes × 2 setups) on 2^28 fresh shots each, using Adam, batch 8192, and a peak learning rate of 1e-2 with cosine decay. Training takes about 9 minutes per noise model on this Mac, one model per core, and scoring about 30 s. A calibration run (uniform noise) picked the budget and learning rate: the LER kept improving from 2^24 to 2^28 shots, and 1e-2 beat 3e-3 and 3e-2. Training settings live in `TrainConfig` and are recorded in each checkpoint and in `results/<noise>/nn_float.json`, so the planned `configs/` YAML files weren't needed. The pipeline is deterministic on one machine: retraining all 24 uniform models from scratch reproduced every test-set failure count exactly.*
- [x] Unit test: the all-zero input, the most common input in practice, must predict "no flip". *Done in `tests/test_nn.py`, on a model trained for 4 s and on all six kept models (three per noise model), which are also checked against PyMatching on fresh shots.*
- [ ] Optional: a small CNN that uses the lattice structure, with rounds as channels. This matters more at d=5. hls4ml supports Conv1D/Conv2D but not 3D convolution. *Not done: at d=3 the MLPs already reach the lookup table. Revisit for d=5.*

**Results, the default model** (`si1000-cz-var`: SI1000 noise, CZ gates, qubit-to-qubit variation). LER ÷ PyMatching's LER on the same shots, lowest to highest over the target range p = 0.05–0.3% (below 1 is better). "32×2" means two hidden layers of 32 units. ✗ marks a model that misses the target. For comparison, the lookup table is at 0.82–0.87. Per-p values are in [`results/si1000-cz-var/nn_float_models.csv`](../results/si1000-cz-var/nn_float_models.csv).

| Model | Parameters | Trained at p = 0.3% | Trained on p = 0.05–0.5% |
|---|---|---|---|
| 16×1 | 417 | 1.15–1.18 ✗ | 1.17–1.21 ✗ |
| 16×2 | 689 | 0.98–1.04 ✗ | 0.98–1.05 ✗ |
| 32×1 | 833 | 0.97–1.05 ✗ | 1.01–1.08 ✗ |
| 16×3 | 961 | 0.93–1.01 | **0.92–0.99 (chosen)** |
| 64×1 | 1,665 | 0.90–0.97 | 0.91–0.98 |
| 32×2 | 1,889 | 0.87–0.95 | **0.88–0.94 (Phase 3 candidate)** |
| 32×3 | 2,945 | **0.84–0.91 (Phase 3 candidate)** | 0.86–0.92 |
| 128×1 | 3,329 | 0.85–0.93 | 0.86–0.92 |
| 64×2 | 5,825 | 0.83–0.90 | 0.84–0.90 |
| 64×3 | 9,985 | 0.83–0.88 | 0.83–0.88 |
| 128×2 | 19,841 | 0.82–0.87 | 0.82–0.87 |
| 128×3 | 36,353 | **0.82–0.87 (best)** | 0.82–0.87 |

- **18 of 24 models meet the target.** The misses are 16×1, 16×2 and 32×1, in both setups.
- **Qubit variation raises the bar for small models.** The smallest model that matches PyMatching is now 16×3 (961 parameters). With CZ gates alone (`si1000-cz`, in [`results/si1000-cz/`](../results/si1000-cz/)), 32×1 (833) still passes, as it did under `si1000`. That run's chosen model is 32×1 at 0.92–1.01× PyMatching, and its best is 128×3 at 0.78–0.86×.
- **The largest models again match the lookup table,** 13–18% below PyMatching. The headroom is a little smaller than with CX gates (§2).

![NN LER vs. p and relative to PyMatching, default model](../results/si1000-cz-var/nn_float_ler.png)
![LER relative to PyMatching vs. parameter count, default model](../results/si1000-cz-var/nn_float_size.png)

**Results, SI1000 with CX gates** (`si1000`, the first SI1000 run). Same layout. For comparison, the lookup table is at 0.79–0.87. Per-p values are in [`results/si1000/nn_float_models.csv`](../results/si1000/nn_float_models.csv), and LERs with error bars in [`results/si1000/nn_float.csv`](../results/si1000/nn_float.csv).

| Model | Parameters | Trained at p = 0.3% | Trained on p = 0.05–0.5% |
|---|---|---|---|
| 16×1 | 417 | 1.14–1.20 ✗ | 1.40–1.42 ✗ |
| 16×2 | 689 | 0.93–1.06 ✗ | 0.94–1.05 ✗ |
| 32×1 | 833 | 0.91–1.03 ✗ | **0.92–1.01 (chosen)** |
| 16×3 | 961 | 0.84–0.96 | 0.88–1.00 |
| 64×1 | 1,665 | 0.84–0.97 | 0.85–0.96 |
| 32×2 | 1,889 | **0.82–0.93 (Phase 3 candidate)** | 0.83–0.94 |
| 32×3 | 2,945 | **0.80–0.89 (Phase 3 candidate)** | 0.80–0.89 |
| 128×1 | 3,329 | 0.80–0.91 | 0.81–0.91 |
| 64×2 | 5,825 | 0.78–0.88 | 0.79–0.89 |
| 64×3 | 9,985 | 0.78–0.87 | 0.78–0.87 |
| 128×2 | 19,841 | 0.78–0.87 | 0.78–0.86 |
| 128×3 | 36,353 | **0.77–0.86 (best)** | 0.78–0.86 |

- **19 of 24 models meet the target.** The misses are all small: 16×1, 16×2, and 32×1 trained at p = 0.3%.
- **SI1000 is harder on small models than uniform noise.** The smallest model that matches PyMatching grows from 689 parameters (16×2, uniform) to 833 (32×1).
- **Depth beats width per parameter.** 16×3 (961 parameters) is as accurate as 64×1 (1,665), and 32×3 (2,945) as 128×1 (3,329). In hardware, depth costs pipeline stages (latency) rather than adders, a trade-off for Phase 4.
- **Returns diminish above about 3,000 parameters.** 32×3 is within 3–5% of the best model.
- **The largest models match the lookup table** (§2), 13–23% below PyMatching.

**Uniform-noise comparison.** The same sweep under uniform noise, for the models trained at p = 0.5%, as LER ÷ PyMatching's LER at each p. Mixture-trained models, plots and per-p LERs are in [`results/uniform/`](../results/uniform/).

| Model | Parameters | 0.1% | 0.2% | 0.3% | 0.5% | 0.7% | 1% |
|---|---|---|---|---|---|---|---|
| Lookup table (§2) | — | 0.819 | 0.834 | 0.845 | 0.870 | 0.887 | 0.906 |
| 16×1 | 417 | 1.212 | 1.244 | 1.236 | 1.232 | 1.235 | 1.239 |
| **16×2 (chosen)** | 689 | 0.906 | 0.936 | 0.951 | 0.999 | 1.015 | 1.032 |
| 32×1 | 833 | 0.950 | 0.996 | 1.009 | 1.041 | 1.072 | 1.110 |
| 16×3 | 961 | 0.872 | 0.890 | 0.902 | 0.945 | 0.966 | 0.993 |
| 64×1 | 1,665 | 0.851 | 0.892 | 0.910 | 0.957 | 0.978 | 1.005 |
| 32×2 | 1,889 | 0.847 | 0.863 | 0.891 | 0.923 | 0.951 | 0.986 |
| 32×3 | 2,945 | 0.820 | 0.848 | 0.858 | 0.892 | 0.909 | 0.942 |
| 128×1 | 3,329 | 0.822 | 0.858 | 0.876 | 0.910 | 0.935 | 0.964 |
| 64×2 | 5,825 | 0.815 | 0.835 | 0.848 | 0.884 | 0.899 | 0.931 |
| 64×3 | 9,985 | 0.807 | 0.828 | 0.839 | 0.871 | 0.891 | 0.910 |
| 128×2 | 19,841 | 0.804 | 0.822 | 0.836 | 0.868 | 0.882 | 0.901 |
| **128×3 (best)** | 36,353 | 0.804 | 0.815 | 0.830 | 0.858 | 0.876 | 0.897 |

Under uniform noise, 22 of 24 models meet the target (p = 0.1–0.5%). The smallest is 16×2, and the sweep keeps it with 16×3 and 32×2 in `results/uniform/models/`. The largest models beat the lookup table by 1–2%.

**Target:** at d=3, match PyMatching within error bars across the target range (SI1000: p = 0.05–0.3%; uniform: 0.1–0.5%): at each of those p, the model isn't significantly worse than PyMatching on the same shots (paired z > −2). **Met** by 18 of 24 models for the default model (19 of 24 under `si1000`, 22 of 24 under uniform noise); the larger ones beat PyMatching by up to 18% (23% under `si1000`).
**Deliverable:** `results/<noise>/nn_float_ler.png`, with PyMatching and the lookup table on the same axes, and the model-size tables above (`nn_float_models.csv`, plus `nn_float_size.png` and the run record `nn_float.json`).
**Exit:** the smallest float model that meets the target. **Done (2026-12-20, default model `si1000-cz-var`): 16×3 trained on the mixture, 961 parameters.** Its margin at p = 0.3% is small (0.99× PyMatching), and quantization will cost some accuracy. So the sweep also keeps the two smallest other architectures that are at least 5% better than PyMatching at every target p, each in its better training setup: 32×2 (1,889 parameters, mixture) and 32×3 (2,945, trained at p = 0.3%). All three are in [`results/si1000-cz-var/models/`](../results/si1000-cz-var/models/). Earlier exits: 32×1 under `si1000` (2026-12-06) and 16×2 under uniform noise (2026-12-05), kept in their own `results/<noise>/models/`.

### Phase 3: Quantize, prune, and build the golden model (1–2 weeks)

Done for the default noise model (2026-12-23). The chosen model was re-selected on 2026-12-28, ranking models by bit operations instead of the first cost proxy, after Phase 4's synthesis showed the proxy misranked them (below).

**Starting models:** the three models Phase 2 keeps for the default noise model in `results/si1000-cz-var/models/`: 16×3, the exit model, which has little margin over PyMatching at p = 0.3%, plus 32×2 and 32×3, which are at least 5% better than PyMatching across the target range. Start QAT from these float checkpoints, or train from scratch, whichever does better.

- [x] **Quantization-aware training with Brevitas:** `QuantLinear` weights at {2, 3, 4, 6, 8} bits and `QuantReLU` activations at {3, 4, 6, 8} bits. The inputs are already 1-bit. Use **fixed-point (power-of-two scale) quantizers**, so that requantizing between layers is a bit shift rather than a multiply. *Done: `qecdec.quant.QuantMLP`, with power-of-two weight and activation scales, and biases stored as integers at the input scale × the weight scale. Calibration runs on the validation shots settled the details:*
  - *One weight scale per unit, not per layer. With one scale per layer, models at 2–3 bits lost most of their accuracy (up to 14× PyMatching's LER), because a layer's few large weights set its scale and round the rest to zero. In the full sweep, at 4 and 6 bits one scale per layer did as well (32×3 w4a4: 0.916× PyMatching vs. 0.930× per unit), so per-unit scales matter only at 2–3 bits, where no model meets the target anyway. They cost nothing in hardwired logic: each unit's shift is a constant, which is just wiring.*
  - *Activations round down (floor), so requantizing is an arithmetic shift with no rounding adder.*
  - *Start from the float weights. QAT from scratch, given as many shots as the float training plus QAT (2^28 + 2^26), matched that only for 32×3 at w4a4 (0.925× vs. 0.930×). It was worse everywhere else, by up to 2× at 3 bits (16×3 w3a4: 2.45× vs. 1.23×).*
  - *QAT takes 2^26 shots at a peak learning rate of 1e-2 with cosine decay. At low bit widths 1e-2 did slightly better than 3e-3, and both did better than 1e-3.*
  - *The inputs are declared to Brevitas as 2-bit unsigned values with scale 1. Their values are still only 0 and 1, but QONNX exports a 1-bit quantizer as bipolar (±1).*
- [x] **Pruning:** iterative magnitude pruning (`torch.nn.utils.prune`) to 50–90% sparsity, with fine-tuning after each step. Every zero weight is logic you don't build. *Done: global magnitude pruning over the hidden layers, in steps to 50, 60, 70, 75, 80, 85 and 90% (the 1-unit output layer isn't pruned). Each step gets 2^25 shots of fine-tuning and is kept as its own model. A unit whose weights are all pruned becomes a constant, which the golden model stores as its activation.*
- [x] **Cost proxy** for picking models before synthesis: the number of nonzero weights × weight bits (or bit operations, BOPs). Replace it with real Yosys/Vivado LUT counts in Phase 4. *Done: `GoldenModel.cost()`, which also gives BOPs and each layer's accumulator width. Phase 4 found BOPs predict synthesized LUTs far better than the proxy (R² 0.99 vs. 0.92 on log LUTs), so models are now ranked by BOPs (2026-12-28).*
- [x] **`golden.py`:** a pure-NumPy integer implementation of the chosen network. It pins down the exact arithmetic the hardware must implement: accumulator widths, rounding mode, saturation, and ReLU/shift order. **This file is the spec for the RTL.** *Done: `qecdec.golden.GoldenModel`, saved as JSON. For each layer:*
  - *`acc = bias + W·a`, computed exactly. Weights are narrow-range signed integers, ±(2^(b−1) − 1).*
  - *Hidden layers: `a' = clamp(acc >> shift, 0, 2^act_bits − 1)`, with one constant shift per unit. The shift is arithmetic, so it rounds down, and a negative shift is a left shift. Clamping after the shift gives the same result as ReLU before it.*
  - *Output: flip when `acc > 0`.*
  - *Each accumulator is as wide as its worst case over all inputs, computed from the weights.*

  *Every scale is a power of two, so Brevitas's float32 arithmetic is exact, and the golden model reproduces Brevitas's output bit for bit, not just its decisions.*
- [x] Check that the golden model and the Brevitas model agree on 10^6 Stim shots. They should match exactly, and any mismatch must be explained. *Done: `uv run scripts/golden_check.py` (about a minute). On 10^6 fresh Stim shots, split evenly over the six test p, the golden model's output accumulator equals Brevitas's logit × 2^k with 0 mismatches. Beyond that, the sweep checks the decisions of all 492 models on all 53,210 distinct test inputs, and `tests/test_quant.py` checks the kept models.*
- [x] **Exhaustive check (d=3 only):** with 24 inputs there are only 16.7M possible inputs. Run the golden model on all of them in chunks and save the full truth table. This makes exhaustive RTL verification possible in Phase 4. *Done: the golden model's and Brevitas's decisions agree on all 16,777,216 inputs. The truth table, 2 MiB at one bit per input, goes to `runs/golden/<noise>/<model>/truth_table.bin`. It isn't committed, since `golden_check.py` regenerates it in about 20 s; its SHA-256 is in `golden_check.json`.*
- [x] **Export:** *Done, in [`results/si1000-cz-var/golden/`](../results/si1000-cz-var/golden/):*
  - integer weights and biases (JSON or `.npz`). *`weights.json`: the golden model, with weights, biases, shifts and widths.*
  - QONNX model (for Track A). *`model.onnx`, checked against the golden model with QONNX's own executor on every test vector: 0 mismatches.*
  - test vectors in `$readmemh` hex format: all-zero, all-one, single-bit, and random Stim shots at several *p*. *4,026 vectors: all-zero, all-one, the 24 single-bit inputs, 1,000 uniformly random inputs, and 500 Stim shots at each of the six test p. The files are `inputs.hex` (bit i = detection event i), `expected_flip.hex`, `expected_acc.hex` (the output accumulator, 11-bit two's complement) and `vectors.csv`.*

**Results** (`uv run scripts/quant_sweep.py`: 492 models, about 73 minutes on this Mac; a rerun only re-scores, in about 2–3 minutes):
- **What was trained:** each of the three parents at every weight × activation width, unpruned and at the seven sparsity steps, plus 12 comparison models (one scale per layer, and QAT from scratch).
- **How it was scored:** every model through its golden model, on Phase 2's fixed test shots.
- **Cost: bit operations (BOPs),** the sum over layers of nonzero weights × weight bits × input bits. Input bits are 1 for the detection events, and the activation width after that.
  - Phase 3 first ranked models by a simpler cost proxy, nonzero weights × weight bits, and chose 32×3 w4a4 at 70% pruned.
  - Phase 4 synthesized the kept models. The proxy ignores activation width, which sets the size of every multiply and sum in the next layer, and BOPs tracked the real LUT counts much better.
  - So the choice was redone by BOPs on 2026-12-28. Every score is unchanged; only the ranking moved.
- **Fresh-shot check:** each model that meets the target, or matches its float parent, on the test shots is re-scored on fresh shots, and a model is only chosen if it passes on both. 78 models pass on the test shots, and the cheapest of so many is often one that got lucky. Under the first cost proxy, the cheapest, 32×3 w4a4 at 75%, failed on the fresh shots (min paired z −2.3). By BOPs, the cheapest that passes on the test shots also passes on the fresh ones.
- **Data:** [`results/si1000-cz-var/quant/`](../results/si1000-cz-var/quant/): `quant_models.csv` (one row per model), `quant.csv` (per p), `quant.json` (the run record), and the 20 kept models in `models/`.

The table gives LER ÷ PyMatching's LER on the same shots, lowest to highest over p = 0.05–0.3%; "w4a3" means 4-bit weights and 3-bit activations.

| Model | BOPs | Cost proxy | Nonzero weights | Accumulator bits | ÷ PyMatching | ÷ float parent |
|---|---|---|---|---|---|---|
| float 32×3 (parent) | — | — | 2,848 (float) | — | 0.84–0.91 | 1 |
| 32×3 w8a8 | 136,504 | 22,264 | 2,783 | 11/20/20/19 | 0.84–0.91 | 1.00 |
| 32×3 w6a6 | 74,520 | 15,840 | 2,640 | 9/16/16/15 | 0.85–0.92 | 1.00–1.01 |
| 32×3 w4a4 | 29,932 | 9,172 | 2,293 | 8/12/12/12 | 0.90–0.97 | 1.06–1.07 |
| 16×3 w8a6 (**lossless**) | 27,856 | 7,096 | 887 | 11/17/17/16 | 0.92–0.99 | 1.00 |
| 32×3 w4a4, 70% pruned (first choice, by the cost proxy) | 10,256 | 3,404 | 851 | 7/11/11/11 | 0.96–1.01 | 1.10–1.14 |
| 32×3 w6a3, 75% pruned | 9,804 | 4,392 | 732 | 9/11/11/12 | 0.94–1.00 | 1.10–1.12 |
| 32×3 w4a4, 75% pruned | 8,488 | 2,896 | 724 | 7/11/11/11 | 0.97–1.01 (fresh shots: up to 1.02, z −2.3 ✗) | 1.11–1.15 |
| **32×3 w4a3, 70% pruned (chosen)** | **8,036** | **3,428** | **857** | **7/10/10/11** | **0.95–1.01** | **1.10–1.13** |
| 32×3 w6a3, 80% pruned | 7,596 | 3,552 | 592 | 9/11/10/12 | 0.96–1.02 (z −2.4 at 0.3% ✗) | 1.12–1.15 |

![Quantized and pruned models: LER relative to PyMatching vs. BOPs](../results/si1000-cz-var/quant/quant_pareto.png)
![The chosen quantized model vs. its float parent, PyMatching and the lookup table](../results/si1000-cz-var/quant/quant_ler.png)

- **The chosen model is 32×3, w4a3, 70% pruned.** It uses 857 of 2,848 weights at 4 bits, with 3-bit activations, and its accumulators are 7, 10, 10 and 11 bits wide.
  - It matches PyMatching across the target range: 0.95–1.01× on the test shots (paired z ≥ −1.3) and 0.95–1.00× on fresh shots (z ≥ −0.6).
  - At p = 0.5%, above the range, it's 3% worse than PyMatching (z −4.1), like the Phase 2 16×3 float model.
- **It replaces the first choice, 32×3 w4a4 at 70% pruned, which is just as accurate.** The two differ only in activation width, 3 bits vs. 4. A paired test of one against the other, on the same shots, finds no significant difference at any target p, on the test shots or the fresh ones (|z| ≤ 1.8; the new one fails less often at 8 of the 10 points). That test was run by hand; the first choice's golden model is in the git history under `results/si1000-cz-var/quant/models/`. The new one has 22% fewer BOPs and 18% fewer LUTs once synthesized (Phase 4).
- **Its penalty against its float parent is 10–13%** (paired z −14 to −17). The parent's 9–16% margin over PyMatching is what quantization and pruning spend.
  - The **lossless** alternative, 16×3 w8a6, matches its float parent within error bars and is 0.92–0.99× PyMatching, at 3.5× the BOPs.
  - Phase 4 built every kept model. The RTL generator takes any golden model.
- **Nothing with 2- or 3-bit weights meets the target.** The cheapest model at each weight width that does, in BOPs: 4 bits, 8,036 (the chosen model); 6 bits, 9,804; 8 bits, 15,920. 3-bit activations are enough.
- **Only the parent with the most margin survives heavy pruning.** 32×3 meets the target up to 75% sparsity at 4 bits. 32×2 meets it only up to 50%, and only at 6 bits or more. 16×3 meets it only unpruned, at 6 bits or more.

**What this means.**

What Phase 3 achieved:
- **A network small enough to build as logic, still at PyMatching's accuracy.** The chosen model has 3,428 bits of weights, about 27× fewer than the float 32×3 model's 2,848 32-bit weights.
- **An exact spec for the RTL.** The golden model agrees with the trained network on every possible input, so in Phase 4 the RTL can be proved correct by checking all 2^24 inputs, not just tested on samples.
- **Cheap arithmetic.**
  - The inputs are single bits, so the first layer needs no multipliers: each input switches a constant in or out of a sum.
  - The other layers multiply 3-bit activations by 4-bit constants, which comes down to a few additions.
  - No accumulator is wider than 11 bits.

Where it falls short:
- **At the realistic operating point the chosen model only ties PyMatching.** Willow-class chips sit at about p = 0.15–0.3%. There it's 0.98–1.01× PyMatching (0.98× at 0.2%, 1.01× at 0.3%). Its 3–5% advantage is at the low end of the range, and at p = 0.5% it's 3% worse.
- **It gives up the float model's margin.** The float 32×3 is 0.84–0.91× PyMatching, close to the lookup table (0.82–0.87×), which estimates the best possible d=3 decoder.
- **Stronger software decoders beat it.** Correlated matching is 6–8% better than plain PyMatching at d=3 and p = 0.2–0.3% (§2), so the chosen model would lose to it there.
- **The cost proxy isn't hardware cost.** It ignores activation width (which sets multiplier size), adder trees and pipeline registers. Real LUT counts could reorder the front. *They did: Phase 4 found smaller models with the same accuracy, so models are now ranked by BOPs, which track LUTs closely.*
- **d=3 demonstrates the approach, not a useful memory.** At p = 0.3%, PyMatching itself fails on 2.6% of 3-round shots. Everything here is also simulated noise.

**Open: the headline model.** The chosen model answers "what's the cheapest network that matches PyMatching?" That's a clean result, but "as accurate as software, and faster" is a weaker headline than "more accurate, and faster". The models that beat PyMatching at the operating point are compared in real LUTs in Phase 4 ("Open: the headline model, in real LUTs"). Every kept model is in [`results/si1000-cz-var/quant/models/`](../results/si1000-cz-var/quant/models/), and `scripts/golden_check.py --model NAME` exports any of them.

**Deliverable:** a Pareto plot of LER vs. cost proxy and the chosen model. *Done: `quant_pareto.png` (now against BOPs) and `quant_ler.png` above. The chosen model and its exports are in `results/si1000-cz-var/golden/`.*
**Exit:** the quantized model's LER is within error bars of the float model's (or the penalty is small and documented), and the golden model matches exactly. **Done (2026-12-23).**
- **Penalty:** the chosen model's is documented above: 10–13% against its float parent, while still matching PyMatching.
- **Exact match:** the golden model equals Brevitas on 10^6 shots and on all 2^24 inputs, and QONNX equals the golden model on all 4,026 test vectors.

### Phase 4: RTL (2–3 weeks)

There are two tracks. **Track B is the main track because it runs entirely on the Mac.** Track A is the comparison point, with its synthesis on the cloud VM. Comparing hand-written RTL against HLS is itself a useful result.

#### Track A: hls4ml

- [ ] **Set up the cloud VM** ([VIVADO_CLOUD_VM.md](VIVADO_CLOUD_VM.md)). hls4ml 1.3.1 builds with `vitis-run`, which needs Vitis 2023.2 or later; 2024.1 is the newest version hls4ml lists as tested.
- [ ] Load the Brevitas model, export it to QONNX, and load it with hls4ml's ONNX/QONNX frontend. Fallback: use the PyTorch frontend on the float model with an `ap_fixed` precision config (post-training quantization).
- [ ] Config: `IOType: io_parallel`, `Strategy: Latency`, `ReuseFactor: 1`. This fully unrolls the network and builds the weights in as constants. Use the **Vitis** backend; Vivado HLS is legacy.
- [ ] Local (Mac, with the GCC shim from §3): run `compile()` and `predict()` for bit-accurate C++ emulation, and get **exact** agreement with `golden.py`. With default precision settings the QONNX route wasn't exact in Phase 0 (§3), so start by checking the precision hls4ml assigns to each layer.
- [ ] **On the VM:** copy over the project that `hls_model.write()` produces, choose the steps in its `build_opt.tcl`, and run `vitis-run --tcl build_prj.tcl --mode hls` (the command `build()` runs). Copy the results back and read them on the Mac with `hls4ml.report.read_vivado_report()`. Record latency (cycles), initiation interval (II), and estimated resources, and export the Verilog/IP.

#### Track B: generated "hardwired" Verilog

- [x] `hw/gen_rtl.py` reads the integer weights and emits Verilog:
  - **Layer 1:** `acc_j = b_j + (x[0] ? w0j : 0) + (x[1] ? w1j : 0) + …`. Zero weights are left out entirely, and there are no multipliers.
  - **ReLU + requantize:** clamp negatives to 0, apply an arithmetic right shift, and saturate to the activation width. The shift is per unit, from `weights.json`, and can be negative (a left shift). The chosen model has none (the first chosen model did), but three of the kept models do, and the random test models cover them.
  - **Later layers:** multiply activations by constant weights. Synthesis turns constant multiplies into shift-and-add logic.
  - **Output:** the sign bit of the final accumulator.
  - **Pipeline:** register between layers, with an option to split large adder trees across stages to raise Fmax. A valid bit travels alongside the data.

  *Done: the generator is [`qecdec/rtl.py`](../qecdec/rtl.py), and `hw/gen_rtl.py` is its command line. The chosen model's RTL is committed as [`hw/rtl/qec_decoder.v`](../hw/rtl/qec_decoder.v), with a JSON summary beside it, and a test fails if it goes out of date. Beyond the plan:*
  - **Constant multiplies are written out** as canonical signed digits, i.e. shifted copies of the activation, rather than left to synthesis. A 4-bit weight needs at most two copies.
  - **Exact widths.** Interval analysis gives each unit's exact accumulator range. Every sum is as narrow as that range allows: 5–7 bits in layer 1, 7–11 bits after it. ReLU and saturation logic is generated only where the range can reach it.
  - **Dead logic is removed.**
    - Units whose activation is constant (1 in layer 2, 4 in layer 3) are folded into the next layer's biases.
    - Units that nothing reads are dropped.
    - That leaves 91 of the 96 hidden units, with 1,212 addends in all.
  - **Sums are split by sign.** Each accumulator is (sum of the positive addends) − (sum of the negative addends), each summed unsigned at its own width. On the first chosen model, that was 4–6% fewer LUTs than mixed-sign sums.
  - **Pipeline:** one register on the inputs, one per hidden layer and one on the output: **latency 5 cycles at II = 1**. `--split K` also registers partial sums of K addends, which adds one stage per layer.
- [x] **Interface:**

  ```verilog
  module qec_decoder #(parameter N_DET = 24) (
      input  wire             clk, rst,
      input  wire             in_valid,
      input  wire [N_DET-1:0] in_dets,
      output wire             out_valid,
      output wire             out_flip
  );  // fixed latency L cycles, II = 1 (one new syndrome per cycle)
  ```

  *Done, with one change: `N_DET` and `LATENCY` are `localparam`s, because the weights fix both. `rst` is synchronous and clears only the valid bits.*
- [x] **Verification:**
  - [x] `verilator --lint-only -Wall` reports no warnings. *Clean, with and without `--split`.*
  - [x] Verilator testbench (C++ or cocotb): stream the Phase 3 vectors through the design and compare against the expected outputs. Then run **all 2^24 inputs** against the golden truth table. At Verilator speeds this takes minutes for a design this small.
    - *Done in C++: [`hw/tb/tb_qec_decoder.cpp`](../hw/tb/tb_qec_decoder.cpp).*
    - *The chosen model passes all 4,026 vectors, then all 16,777,216 inputs back to back against `golden_check.py`'s truth table, with 0 mismatches.*
    - *That takes seconds, not minutes: 5 s to build and 3.5 s to run.*
  - [x] Icarus + VCD for quick waveform debugging.
    - *Done: [`hw/tb/tb_qec_decoder.v`](../hw/tb/tb_qec_decoder.v) runs the vectors with random gaps in `in_valid`.*
    - *It checks each output's value and its exact latency.*
    - *`+vcd=FILE` dumps the waveforms.*
  - [x] Reset and back-pressure-free streaming tests (valid gaps, back-to-back inputs).
    - *Done in the Verilator testbench's stream mode: 2M cycles with random gaps in `in_valid`, half the inputs sparse, and random resets lasting 1–4 cycles.*
    - *It checks `out_valid` and `out_flip` every cycle against a delay-line model; 1,317,397 outputs were checked.*
  - *Mutation checks, run by hand on the first chosen model:*
    - *These deliberate bugs are all caught: a bias off by one (wrong on 0.07% of inputs), a shift off by one, a dropped addend, a latency of 4 or 6, and a reset that doesn't clear the valid bits.*
    - *Only the stream test catches the reset bug.*
  - *In CI: [`tests/test_rtl.py`](../tests/test_rtl.py) runs the chosen model through lint, the vectors, all 2^24 inputs, a shorter stream test, and the Icarus testbench. It also checks that the testbench catches a wrong bias, and checks random models against their golden models on every input. The random models cover 1–4-bit activations, saturation, negative shifts, constant units, unused inputs, and `--split`.*
- [x] **Resource estimates on the Mac:**
  - Yosys `synth_xilinx -family xc7` gives LUT, FF, and carry counts close to Vivado's.
  - `synth_ice40` and `synth_ecp5` answer whether the design fits on those parts.
  - nextpnr gives real timing for iCE40/ECP5. *Not done: nextpnr isn't installed (below).*
- [x] Sweep the Phase 3 Pareto models through Yosys, and replace the cost proxy with real LUT counts. Start with the chosen model and the headline candidates (now in "Open: the headline model, in real LUTs" below), and pick the headline model from real LUT counts and Fmax (§9).
  - *Done: `scripts/rtl_check.py` generates, verifies, and synthesizes all 20 models Phase 3 keeps, plus the chosen model with `--split 8`.*
  - *Every design passes lint, all 2^24 inputs, and the stream test.*
  - *The headline model isn't picked yet: see "Open: the headline model, in real LUTs" below.*

**Results.**
- **How it was run:** `uv run scripts/rtl_check.py` with Yosys 0.71, Verilator 5.054 and Icarus 13.0 on the Mac.
  - The first run takes about 2.5 h, almost all of it Yosys on the large models.
  - After that it takes a few minutes, because synthesis results are cached by RTL, script and Yosys version.
- **Data:** [`results/si1000-cz-var/rtl/`](../results/si1000-cz-var/rtl/): `rtl_designs.csv` (one row per design) and `rtl_check.json` (the run record).

The chosen model, synthesized by Yosys:

| Target | LUTs | FFs | Carry cells | DSPs | Fits on |
|---|---|---|---|---|---|
| Artix-7, `synth_xilinx` | 4,862 | 297 | 327 CARRY4 | 0 | Arty A7-35T (23% of 20,800), PYNQ-Z2 (9%) |
| Artix-7, sums on the carry chain | 3,014 | 296 | 1,774 CARRY4 | 0 | (the same parts; see below) |
| iCE40, `synth_ice40` | 6,003 LUT4 | 297 | 748 | 0 | HX8K at 78%, near the ~80% limit for routing; not UP5K (114%) |
| ECP5, `synth_ecp5` | 5,836 LUT4 | 297 | 567 CCU2C | 0 | ECP5-25F and up (29% of 24,288, counting each CCU2C as two LUT4s) |
| Chosen with `--split 8` (Artix-7, `synth_xilinx`) | 4,071 | 1,624 | 585 CARRY4 | 0 | latency 9; logic depth 12 instead of 16 |

The first chosen model (32×3 w4a4, 70% pruned, picked by the cost proxy) took 5,960 LUTs and 368 FFs under `synth_xilinx`. Phase 3 now ranks models by BOPs, and the model that picks is 18% smaller at the same accuracy.

![Accuracy vs. synthesized LUTs for every model Phase 3 kept, and LUTs vs. two cost estimates](../results/si1000-cz-var/rtl/rtl_cost.png)

- **The two Artix-7 numbers bracket Vivado.**
  - Yosys's default flow merges each long sum into one multi-input adder and builds it from LUTs.
  - Keeping each two-input add on the carry chain (`alumacc -macc-only`, the `xc7-carry` target in `qecdec/hwtools.py`) uses 38% fewer LUTs (38–49% across the kept models) but 5.4× the CARRY4s.
  - Vivado's mapping is likely to land between the two. Its real numbers need Track A's VM.
- **No clock speed yet.**
  - Yosys's `sta` has no timing data for the Xilinx flip-flops, and nextpnr isn't installed.
  - The stand-in is logic depth: 16 LUT levels in the slowest stage, on a generic 6-LUT mapping without carry chains, so it's only a proxy. `--split 8` cuts that to 12.
  - Real Fmax needs nextpnr-ecp5 (from the OSS CAD Suite, not in Homebrew) or Vivado on the VM.
- **What fits where** (under about 80% of the part, a common rule of thumb that leaves room for routing):
  - **Arty A7-35T (20,800 LUTs):** every kept model up to 16,261 LUTs, under `synth_xilinx`, which includes all the headline candidates below.
  - **ECP5-45F:** every kept model up to the unpruned 32×3 w6a4 (78%, counting carry cells).
  - **iCE40:** only the chosen model fits, on an HX8K at 78%. None fits on an UP5K.

**The cost proxy was a poor guide to LUTs.**
- On the kept models, the Phase 3 cost proxy (nonzero weights × weight bits) explains log LUTs with R² = 0.92.
- Bit operations (BOPs: nonzero weights × weight bits × input bits) do much better, with R² = 0.99, at 0.45–0.66 LUTs per BOP. This holds on both kept sets, the one picked by the proxy and the one picked by BOPs.
- The proxy's blind spot is activation width:
  - each extra activation bit widens every multiply and sum in the next layer;
  - so at the same proxy, the unpruned 32×3 with 6-bit weights takes 26,376 LUTs with 4-bit activations, 38,882 with 6-bit and 46,838 with 8-bit.
- **So Phase 3 now ranks models by BOPs (2026-12-28).** The re-selection changed the chosen model, and it changed the kept set by about half.
  - The chosen model is now 32×3 w4a3 at 70% pruned, 18% smaller at the same accuracy.
  - The first chosen model, 32×3 w4a4 at 70%, is no longer on the front: 32×3 w6a3 at 75% has fewer BOPs and is more accurate.

**Open: the headline model, in real LUTs.**

| Model | LUTs (× chosen) | BOPs | ÷ PyMatching at p = 0.2% / 0.3% |
|---|---|---|---|
| 32×3 w4a3, 70% pruned (chosen) | 4,862 (1×) | 8,036 | 0.98 / 1.01 |
| 32×3 w4a3, 60% pruned | 7,052 (1.5×) | 10,924 | 0.96 / 1.00 |
| 32×3 w6a4, 60% pruned | 13,020 (2.7×) | 21,438 | 0.94 / 0.95 |
| 16×3 w8a6 (lossless) | 15,069 (3.1×) | 27,856 | 0.95 / 0.99 |
| 32×3 w6a4, 50% pruned | 16,261 (3.3×) | 27,252 | 0.92 / 0.94 |

- **Tying PyMatching costs about 4,900 LUTs.** At p = 0.2% the chosen model is 2% better than PyMatching on the test shots (z +2.5) and 1% better on fresh shots (z +1.3); at 0.3% it's level on both (1.01× and 1.00×, within error bars). 32×3 w6a3 at 75% (5,453 LUTs) is about the same.
- **Beating PyMatching by about 5% at the operating point costs 2.7× as much:** 13,020 LUTs for 32×3 w6a4 at 60%. Beating it by 6–8% costs 3.3×: 16,261 LUTs for 32×3 w6a4 at 50%.
- **Both fit on an Arty A7-35T.** So the price of the bigger models is a larger share of the chip, and possibly a slower clock: their slowest stages are 24–25 LUT levels deep, against the chosen model's 16.
- **The choice is §9's.** Clock speeds from place and route would settle the part that depends on timing.

**Expected order of magnitude:** a few pipeline stages at 200–300 MHz on Artix-7, i.e. **tens of ns** latency at II = 1. That's well under the 1 µs syndrome round. *So far: 5 cycles at II = 1. The clock speed is still unmeasured.*
**Deliverable:** a comparison table of Track A vs. Track B: cycles, Fmax, ns, LUT, FF, DSP.
**Exit:** the RTL matches the golden model bit for bit on all 2^24 inputs (d=3), and synthesis reports exist for the chosen model. **Track B: done (2026-12-25)**, with Yosys estimates. The clock speed and Vivado's numbers are still to come.

### Phase 5: FPGA implementation and on-board measurement (optional, ~2 weeks)

- [ ] **Vivado on the cloud VM** (Tcl, non-project mode): synthesize, place, and route, then read the timing report. Sweep the clock constraint (100 → 200 → 300 MHz) to find the fastest clock that still meets timing. Latency in ns = L cycles × clock period. Copy the bitstream back and load it onto the board from the Mac.
- [ ] **On-chip measurement harness** (recommended; measures the decoder rather than the I/O):
  - BRAM holds K test vectors and their expected outputs from Phase 3.
  - A controller streams the vectors into the decoder, one per cycle.
  - A free-running cycle counter timestamps `in_valid` and `out_valid`, and a mismatch counter counts errors.
  - Results are reported over UART (Arty) or through AXI-Lite registers (PYNQ).
- [ ] **What to expect:** the design is fully synchronous, so the on-board cycle count will equal the simulated one. The board run shows the design meets timing and works at speed, and it lets you push many vectors through quickly. To measure wall-clock latency *including* I/O, toggle two GPIO pins (inputs latched, output ready) and measure the gap with a scope or logic analyzer.
- [ ] **PYNQ-Z2 extra:** a Python overlay pushes Stim shots through AXI DMA, and you compute the LER from the hardware outputs and compare it with software. AXI/DMA overhead (µs) will dwarf the decoder latency (ns), so report the two separately.
- [ ] Optional: Vivado power estimate.

**Exit:** the board's outputs match the golden model 100%, and the latency table is filled in from real post-route timing.

### Phase 6: Results and write-up (1 week)

- [ ] README covering the problem, method, results, and exact reproduction commands.
- [ ] Plots:
  - LER vs. *p* (PyMatching, the d=3 lookup table, float NN, quantized NN = hardware)
  - LER vs. LUTs (Pareto)
  - latency comparison
- [ ] Put the latency in context: FPGA ns vs. the 1 µs syndrome round, and vs. PyMatching's batch CPU throughput, which is not the same thing as single-shot latency.
- [ ] Be honest about limitations: block decoding rather than streaming, simulated noise only, and small distance.

---

## 7. Timeline summary

| Phase | Effort | Needs Linux? | Needs a board? |
|---|---|---|---|
| 0. Setup | 2–3 days | No | No |
| 1. Simulation + baseline | 1 week | No | No |
| 2. Float NN | 2 weeks | No | No |
| 3. Quantize, prune, golden model | 1–2 weeks | No | No |
| 4. RTL (Track B / Track A) | 2–3 weeks | Track A synthesis only (cloud VM) | No |
| 5. FPGA + on-board measurement | ~2 weeks | Yes, cloud VM (or ECP5 instead) | Yes |
| 6. Write-up | 1 week | No | No |
| **Total** | **~9–12 weeks** | | |

**Milestones:**
- **M1:** baseline reproduced (end of Phase 1).
- **M2:** quantized NN matches PyMatching at d=3 (end of Phase 3). **Reached (2026-12-23).**
- **M3:** RTL verified exhaustively, with synthesis numbers (end of Phase 4). **This is a complete project on its own.** **Mostly reached (2026-12-25):** the RTL is verified on all 2^24 inputs and has Yosys resource estimates. The clock speed is still missing.
- **M4:** latency measured on a board (end of Phase 5).

---

## 8. Risks and mitigations

| Risk | Likelihood | Mitigation |
|---|---|---|
| NN doesn't match PyMatching | Resolved at d=3 for the float NN (Phase 2: up to 23% better under SI1000); higher at d=5 | Train on more data and a mixture of *p*; use a wider first layer; try a CNN. Small NNs matching MWPM at d=3 is well documented. |
| Quantization or pruning costs too much accuracy | Resolved at d=3 (Phase 3: 4-bit weights, 3-bit activations, 70% pruned, no worse than PyMatching at p = 0.05–0.3%) | Use QAT rather than post-training quantization; keep the first layer's weights or accumulator wider; prune iteratively with fine-tuning. |
| Software and hardware disagree | Medium | `golden.py` defines exact semantics, and the exhaustive 2^24 check catches every disagreement at d=3. |
| hls4ml quirks | Medium | Phase 0 found two: Apple clang can't build the C++ emulation (solved by using GCC), and the QONNX route isn't bit-exact by default (open, Phase 4). Track B doesn't depend on hls4ml. |
| Cloud VM setup fails or costs too much | Low | Stop the VM between sessions and set a budget alert. Fallbacks: the Rosetta route on the Mac, or Track B + Yosys + an ECP5/iCE40 board, which can carry the project to M3/M4 without Vivado. |
| Too few shots at low *p* | Low | Budget shots for ~100 failures per point and always report error bars. |
| Scope creep (d=5, streaming) | High | Treat d=5 and streaming as stretch goals, and only start them after M3. |

---

## 9. Open decisions

1. **How to get Vivado: decided (2026-11-30).** A cloud x86 Linux VM, set up when Phase 4 Track A starts ([VIVADO_CLOUD_VM.md](VIVADO_CLOUD_VM.md)).
2. **Board:** PYNQ-Z2, Arty A7, or ECP5. Decide after Phase 4, once synthesis numbers exist.
3. **Final scope:** stop at d=3 (M3/M4), or continue to d=5 and/or streaming decoding.
4. **Headline model:** the cheapest model that matches PyMatching (Phase 3's chosen model, which ties PyMatching at p = 0.2–0.3%), or a costlier one that beats it there. *Re-selected by BOPs on 2026-12-28. In real LUTs (Phase 4, Track B), the chosen model takes 4,862. Beating PyMatching by about 5% at p = 0.2–0.3% takes 13,020 LUTs (2.7×), and by 6–8% takes 16,261 (3.3×). Decide, ideally once place and route gives clock speeds.*

---

## 10. Stretch goals

- **Distance 5:** 120 inputs. Needs much more training data and a larger network; a CNN or a per-round recurrent model is likely needed.
- **Streaming / sliding-window decoding:** consume one syndrome round per cycle and commit corrections for older rounds, which is closer to a real control system.
- **LogicNets-style mapping:** limit each neuron's fan-in so the whole neuron becomes a few LUTs, for extreme throughput.
- **Binarized or ternary weights:** neurons reduce to popcounts.
- **Robustness:** generalization to unseen *p*, other noise models (biased noise, per-qubit calibrated noise), or public experimental surface-code datasets (Google Quantum AI has released syndrome data from its surface-code experiments).
- **Hardware comparison:** a hardware lookup-table or Union-Find decoder on the same FPGA.

---

## 11. Reading list

- C. Gidney, "Stim: a fast stabilizer circuit simulator," *Quantum* (2021).
- O. Higgott & C. Gidney, "Sparse Blossom: correcting a million errors per core second with minimum-weight matching" (PyMatching v2).
- S. Varsamopoulos, B. Criger, K. Bertels, "Decoding small surface codes with feedforward neural networks," *Quantum Sci. Technol.* (2018).
- J. Overwater, M. Babaie, F. Sebastiano, "Neural-network decoders for quantum error correction using surface codes: a space exploration of the hardware cost-performance tradeoffs," *IEEE TQE* (2022). Closest prior work to this project.
- P. Das et al., "LILLIPUT: a lightweight low-latency lookup-table decoder for near-term quantum error correction," *ASPLOS* (2022).
- J. Bausch et al., "Learning high-accuracy error decoding for quantum processors" (AlphaQubit), *Nature* (2024). The accuracy ceiling for NN decoders, at a hardware cost far beyond this project.
- J. Duarte et al., "Fast inference of deep neural networks in FPGAs for particle physics" (hls4ml), *JINST* (2018).
- Y. Umuroglu et al., "LogicNets: co-designed neural networks and circuits for extreme-throughput applications," *FPL* (2020).
