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
| Noise | Circuit-level depolarizing noise (Stim's generated circuits) | SI1000, biased noise, real device data |
| Decoding | Block decoding: one decision per experiment | Streaming / sliding-window decoding |
| Model | Quantized, pruned MLP | CNN, binarized/ternary nets, LogicNets-style LUT mapping |
| Hardware | RTL that matches the software model bit for bit in Verilator/Icarus, with synthesis estimates | Placed and routed on an FPGA, latency measured on the board |

**Non-goals:** beating state-of-the-art decoders, connecting to real qubit control hardware, transformer decoders (AlphaQubit-style models are far too large for this hardware).

---

## 2. Why this is interesting

- **The latency budget is real.** Superconducting qubits run a syndrome round about every 1 µs. If the decoder is slower than the syndrome rate, a backlog builds up. FPGA logic gives a fixed latency of tens of nanoseconds with no variation. Software decoders are fast on average, but their latency varies and the data has to travel to and from the CPU.
- **A lookup table doesn't scale.** At distance 3 with 3 noisy rounds there are 24 detection-event bits, so a full table needs 2^24 ≈ 16.7M entries. Even at one bit per entry that's 16.8 Mbit, about 3.4× the on-chip block RAM of the largest board considered (4.9 Mbit on the PYNQ-Z2 and Arty A7-100T). A table of only the common inputs is smaller, but it then needs a second decoder for the rest. At distance 5 with 5 rounds there are 120 bits, and a table is impossible. A neural network acts as a compressed version of that table.
- **The hardware is cheaper than it looks.** The inputs are binary, so the first layer needs no multipliers: each neuron just adds the weights of the detectors that fired. Multiplying by a low-bit constant weight becomes shift-and-add, and weights pruned to zero take no logic at all.

### Reference numbers (measured)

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

The d=3 and d=5 curves cross between 0.5% and 1%, which is the expected circuit-level threshold behavior. The throughput column is the time per shot when decoding a large batch, *not* the latency of decoding a single shot. Phase 1 reproduces it: every point agrees within error bars (|z| ≤ 2.2), and the curves cross at p ≈ 0.62% ([`results/baseline.csv`](../results/baseline.csv), [plot](../results/baseline_ler.png)).

### Headroom above PyMatching (measured)

Two more reference decoders, measured on 2026-12-05 with the same circuits and package versions as the table above. These came from one-off scripts. Phase 2 adds both decoders to `qecdec/` and regenerates the numbers.

**Correlated matching** is PyMatching with `enable_correlations=True`. It uses the correlations between X- and Z-type detection events that plain matching ignores. Both decoders saw the same shots: seed 7, with enough shots for about 3,000 plain-matching failures, capped at 5×10^6. A positive paired z means correlated matching is better.

| d | p | Plain LER | Correlated LER | Correlated ÷ plain | Paired z |
|---|---|---|---|---|---|
| 3 | 0.1% | 7.66e-4 | 1.12e-3 | 1.46 | −25.0 |
| 3 | 0.3% | 6.44e-3 | 6.95e-3 | 1.08 | −5.9 |
| 3 | 0.5% | 1.72e-2 | 1.65e-2 | 0.96 | +3.8 |
| 3 | 1.0% | 5.80e-2 | 5.79e-2 | 1.00 | +0.3 |
| 5 | 0.1% | 1.32e-4 | 1.09e-4 | 0.83 | +4.6 |
| 5 | 0.3% | 3.26e-3 | 2.33e-3 | 0.71 | +18.4 |
| 5 | 0.5% | 1.41e-2 | 1.08e-2 | 0.77 | +15.9 |
| 5 | 1.0% | 8.49e-2 | 7.53e-2 | 0.89 | +8.2 |

At d=3, correlated matching is *worse* at p ≤ 0.3% and no different at 0.5–1% (|z| < 4), so it isn't a stronger d=3 baseline. Why it hurts at d=3 hasn't been investigated. At d=5 it's 11–29% better at every *p*, so it's the extra reference for d=5. In software it's also 2–3× slower than plain matching.

**Lookup table (d=3 only).** For each *p*, sample 10^8 training shots (seed 1000) and map each of the 2^24 possible inputs to the observable value seen most often with it. Inputs never seen in training (0.02–0.56% of test shots) fall back to correlated matching. The table and PyMatching are scored on the same independent test shots: seed 2000, with enough shots for about 5,000 PyMatching failures, capped at 5×10^6.

| p | PyMatching LER | Lookup-table LER | Lower by | Distinct inputs seen in training |
|---|---|---|---|---|
| 0.1% | 7.85e-4 | 6.34e-4 | 19% | 36,103 |
| 0.3% | 6.61e-3 | 5.59e-3 | 15% | 174,705 |
| 0.5% | 1.69e-2 | 1.44e-2 | 15% | 385,965 |
| 1.0% | 5.87e-2 | 5.26e-2 | 10% | 1,219,923 |

Every difference is significant: z = 5.5–9, computed unpaired, which understates it. The table is a real decoder scored on shots it never saw, so its LER is an upper bound on the best achievable LER. An optimal d=3 decoder is therefore at least 10–19% better than PyMatching, and that's the headroom the NN can aim for in Phase 2. The method stops at d=3, because d=5 has 2^120 possible inputs.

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
| iCEBreaker (iCE40 UP5K) | iCE40UP5K | 5,280 LUT4 | 8 | Yosys + nextpnr (runs on the Mac) | Cheapest option. A pruned d=3 MLP at 4 bits is a few thousand LUT4s by rough estimate, so it's tight but possibly fits. Check with Yosys before buying. d=5 won't fit. |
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
├── configs/                  # YAML: code distance, rounds, p, model, quantization
├── qecdec/                   # Python package
│   ├── sim.py                # Stim circuit construction + sampling
│   ├── baselines.py          # the shared Decoder interface; PyMatching, correlated matching (d=5), d=3 lookup table
│   ├── data.py               # on-the-fly training batches, fixed test sets
│   ├── models.py             # float + Brevitas-quantized MLPs
│   ├── train.py
│   ├── evaluate.py           # LER sweeps, error bars, Sinter custom-decoder wrapper
│   ├── reference.py          # the §2 table as exact counts (tests and sweep checks)
│   ├── golden.py             # integer-only reference model (the RTL spec)
│   └── export.py             # integer weights, test vectors, QONNX
├── hw/
│   ├── gen_rtl.py            # Python → Verilog generator (Track B)
│   ├── rtl/                  # generated + hand-written Verilog
│   ├── tb/                   # Verilator C++ / cocotb testbenches
│   ├── hls/                  # hls4ml projects (Track A, generated)
│   ├── synth/                # Yosys scripts; Vivado Tcl (non-project mode); constraints
│   └── harness/              # on-board measurement harness (BRAM vectors, counters, UART/AXI)
├── tests/                    # pytest: sim sanity, golden == quantized model, etc.
├── scripts/                  # sweeps, plotting (baseline_sweep.py: Phase 1)
└── results/                  # CSVs, plots, synthesis/timing reports (small files only)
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
- [x] Reproduce the reference table (§2) and plot LER vs. p for d=3 and d=5: `uv run scripts/baseline_sweep.py`. It writes the CSV, a JSON record of the run (settings, package versions, machine, git commit), and the plot, then checks both exit criteria and exits nonzero if either fails. Result: all 8 shared points agree with §2 (|z| ≤ 2.2), and the curves cross at p ≈ 0.62%.
- [x] **Tests and CI.** *Done: 39 tests. The first CI run passed in 25 s, including about 6 s of tests.* Add `tests/` with pytest checks for `sim.py`, `baselines.py` and `evaluate.py`: detector counts, output shapes, and PyMatching's LER against the §2 table. Add a GitHub Actions workflow, `.github/workflows/ci.yml`, that installs uv with the `astral-sh/setup-uv` action and runs `uv sync --locked` and `uv run pytest` on every pull request and every push to `main`.
  - **Compare LERs within error bars, not exactly.** CI runs on x86 Linux, and Stim's seeded samples differ across CPU architectures. The §2 table came from an arm64 Mac.
  - **Use CPU-only PyTorch on Linux.** By default, `torch` on Linux pulls in the multi-GB CUDA build. In `pyproject.toml`, point it at PyTorch's CPU package index for Linux only (a `[tool.uv.sources]` entry with an explicit `pytorch-cpu` index, as in uv's PyTorch guide), and keep the default package on macOS.
  - **Keep the run to a few minutes:** use enough shots for tight error bars, and no more.
  - **Then switch workflows.** Once CI passes, add a GitHub branch rule that requires it before merging into `main`. From then on, work on branches and merge through pull requests. *Done: the "Protect main" ruleset requires a pull request and a passing `pytest` check (from GitHub Actions) before merging, and blocks force pushes and deleting `main`. Repo admins can bypass it.*
  - **Later phases add their own checks:** the golden model vs. the quantized model (Phase 3), and Verilator/Icarus RTL tests (Phase 4; install `verilator` and `iverilog` on the runner with `apt`). hls4ml's C++ emulation works on the Linux runner without the GCC shim, because `g++` there is GCC.
- ~~Optional: a code-capacity lookup-table decoder (perfect measurements) to build intuition.~~ **Dropped (2026-12-05).** With perfect measurements, the d=3 table has only 16 entries, and nothing from it carries over to the 24-input circuit-level problem. A lookup table over the real d=3 inputs is far more useful. It moved to Phase 2 as the accuracy ceiling (§2, "Headroom above PyMatching").

**Deliverable:** `results/baseline_ler.png` and `results/baseline.csv` (plus `results/baseline.json`, the run record).
**Exit:** the curves match the reference table, the d=3 and d=5 curves cross between 0.5% and 1%, and CI runs the tests on every pull request. **Done (2026-12-05).**

### Phase 2: Float NN decoder (2 weeks)

- [ ] **Input:** 24 detection-event bits (d=3, r=3) as 0/1 floats. **Output:** one logit for "observable flipped", trained with binary cross-entropy loss. In hardware, the output is just the sign of the logit, so no sigmoid is needed.
- [ ] **Data:** generate fresh Stim batches every training step, which gives an effectively infinite dataset with no overfitting. Keep a fixed held-out test set for each *p*, and score PyMatching, the lookup table and the NN on the same shots.
- [ ] **Reference decoders** in `baselines.py`, measured in §2 ("Headroom above PyMatching"):
  - **d=3 lookup table, the accuracy ceiling.** For each *p*, map each of the 2^24 inputs to its most common observable value over 10^8 training shots, with matching as the fallback for inputs not seen in training. Its training shots must be independent of the test sets. It's a reference line on the plot, not a hardware candidate: the full table doesn't fit on-chip (§2).
  - **Correlated matching, d=5 only.** PyMatching with `enable_correlations=True`. At d=5 it's 11–29% better than plain matching. At d=3 it's no better, and worse at low *p*, so plain PyMatching stays the d=3 target.
- [ ] **Training distribution:** at p = 0.1%, 84% of d=3 shots have no detection events and are trivially "no flip". Training only at low *p* wastes most of the compute. Compare two setups:
  - (a) train at a single *p* around 0.5%
  - (b) train on a mixture of *p* from 0.1% to 1%

  In both cases, evaluate across the full range.
- [ ] **Model sweep:** MLP with hidden widths {16, 32, 64, 128} and depths {1, 2, 3}. Log parameter count and LER for each.
- [ ] Unit test: the all-zero input, the most common input in practice, must predict "no flip".
- [ ] Optional: a small CNN that uses the lattice structure, with rounds as channels. This matters more at d=5. hls4ml supports Conv1D/Conv2D but not 3D convolution.

**Target:** at d=3, match PyMatching within error bars for p from 0.1% to 0.5%. There's room to do better: the lookup table is 10–19% below PyMatching (§2), so the best possible d=3 decoder is at least that good. A NN can capture some of that gap by using the correlations between X- and Z-type detection events that matching throws away. Report where each model lands between PyMatching and the lookup table, but don't promise to beat PyMatching in advance.
**Deliverable:** `results/nn_float_ler.png`, with PyMatching and the lookup-table ceiling on the same axes, and a table of model size vs. LER.
**Exit:** the smallest float model that meets the target.

### Phase 3: Quantize, prune, and build the golden model (1–2 weeks)

- [ ] **Quantization-aware training with Brevitas:** `QuantLinear` weights at {2, 3, 4, 6, 8} bits and `QuantReLU` activations at {3, 4, 6, 8} bits. The inputs are already 1-bit. Use **fixed-point (power-of-two scale) quantizers**, so that requantizing between layers is a bit shift rather than a multiply.
- [ ] **Pruning:** iterative magnitude pruning (`torch.nn.utils.prune`) to 50–90% sparsity, with fine-tuning after each step. Every zero weight is logic you don't build.
- [ ] **Cost proxy** for picking models before synthesis: the number of nonzero weights × weight bits (or bit operations, BOPs). Replace it with real Yosys/Vivado LUT counts in Phase 4.
- [ ] **`golden.py`:** a pure-NumPy integer implementation of the chosen network. It pins down the exact arithmetic the hardware must implement: accumulator widths, rounding mode, saturation, and ReLU/shift order. **This file is the spec for the RTL.**
- [ ] Check that the golden model and the Brevitas model agree on 10^6 Stim shots. They should match exactly, and any mismatch must be explained.
- [ ] **Exhaustive check (d=3 only):** with 24 inputs there are only 16.7M possible inputs. Run the golden model on all of them in chunks and save the full truth table. This makes exhaustive RTL verification possible in Phase 4.
- [ ] **Export:**
  - integer weights and biases (JSON or `.npz`)
  - QONNX model (for Track A)
  - test vectors in `$readmemh` hex format: all-zero, all-one, single-bit, and random Stim shots at several *p*

**Deliverable:** a Pareto plot of LER vs. cost proxy and the chosen model.
**Exit:** the quantized model's LER is within error bars of the float model's (or the penalty is small and documented), and the golden model matches exactly.

### Phase 4: RTL (2–3 weeks)

There are two tracks. **Track B is the main track because it runs entirely on the Mac.** Track A is the comparison point, with its synthesis on the cloud VM. Comparing hand-written RTL against HLS is itself a useful result.

#### Track A: hls4ml

- [ ] **Set up the cloud VM** ([VIVADO_CLOUD_VM.md](VIVADO_CLOUD_VM.md)). hls4ml 1.3.1 builds with `vitis-run`, which needs Vitis 2023.2 or later; 2024.1 is the newest version hls4ml lists as tested.
- [ ] Load the Brevitas model, export it to QONNX, and load it with hls4ml's ONNX/QONNX frontend. Fallback: use the PyTorch frontend on the float model with an `ap_fixed` precision config (post-training quantization).
- [ ] Config: `IOType: io_parallel`, `Strategy: Latency`, `ReuseFactor: 1`. This fully unrolls the network and builds the weights in as constants. Use the **Vitis** backend; Vivado HLS is legacy.
- [ ] Local (Mac, with the GCC shim from §3): run `compile()` and `predict()` for bit-accurate C++ emulation, and get **exact** agreement with `golden.py`. With default precision settings the QONNX route wasn't exact in Phase 0 (§3), so start by checking the precision hls4ml assigns to each layer.
- [ ] **On the VM:** copy over the project that `hls_model.write()` produces, choose the steps in its `build_opt.tcl`, and run `vitis-run --tcl build_prj.tcl --mode hls` (the command `build()` runs). Copy the results back and read them on the Mac with `hls4ml.report.read_vivado_report()`. Record latency (cycles), initiation interval (II), and estimated resources, and export the Verilog/IP.

#### Track B: generated "hardwired" Verilog

- [ ] `hw/gen_rtl.py` reads the integer weights and emits Verilog:
  - **Layer 1:** `acc_j = b_j + (x[0] ? w0j : 0) + (x[1] ? w1j : 0) + …`. Zero weights are left out entirely, and there are no multipliers.
  - **ReLU + requantize:** clamp negatives to 0, apply an arithmetic right shift, and saturate to the activation width.
  - **Later layers:** multiply activations by constant weights. Synthesis turns constant multiplies into shift-and-add logic.
  - **Output:** the sign bit of the final accumulator.
  - **Pipeline:** register between layers, with an option to split large adder trees across stages to raise Fmax. A valid bit travels alongside the data.
- [ ] **Interface:**

  ```verilog
  module qec_decoder #(parameter N_DET = 24) (
      input  wire             clk, rst,
      input  wire             in_valid,
      input  wire [N_DET-1:0] in_dets,
      output wire             out_valid,
      output wire             out_flip
  );  // fixed latency L cycles, II = 1 (one new syndrome per cycle)
  ```
- [ ] **Verification:**
  - [ ] `verilator --lint-only -Wall` reports no warnings.
  - [ ] Verilator testbench (C++ or cocotb): stream the Phase 3 vectors through the design and compare against the expected outputs. Then run **all 2^24 inputs** against the golden truth table. At Verilator speeds this takes minutes for a design this small.
  - [ ] Icarus + VCD for quick waveform debugging.
  - [ ] Reset and back-pressure-free streaming tests (valid gaps, back-to-back inputs).
- [ ] **Resource estimates on the Mac:**
  - Yosys `synth_xilinx -family xc7` gives LUT, FF, and carry counts close to Vivado's.
  - `synth_ice40` and `synth_ecp5` answer whether the design fits on those parts.
  - nextpnr gives real timing for iCE40/ECP5.
- [ ] Sweep the Phase 3 Pareto models through Yosys, and replace the cost proxy with real LUT counts.

**Expected order of magnitude:** a few pipeline stages at 200–300 MHz on Artix-7, i.e. **tens of ns** latency at II = 1. That's well under the 1 µs syndrome round.
**Deliverable:** a comparison table of Track A vs. Track B: cycles, Fmax, ns, LUT, FF, DSP.
**Exit:** the RTL matches the golden model bit for bit on all 2^24 inputs (d=3), and synthesis reports exist for the chosen model.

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
  - LER vs. *p* (PyMatching, the d=3 lookup-table ceiling, float NN, quantized NN = hardware)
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
- **M2:** quantized NN matches PyMatching at d=3 (end of Phase 3).
- **M3:** RTL verified exhaustively, with synthesis numbers (end of Phase 4). **This is a complete project on its own.**
- **M4:** latency measured on a board (end of Phase 5).

---

## 8. Risks and mitigations

| Risk | Likelihood | Mitigation |
|---|---|---|
| NN doesn't match PyMatching | Low at d=3, higher at d=5 | Train on more data and a mixture of *p*; use a wider first layer; try a CNN. Small NNs matching MWPM at d=3 is well documented. |
| Quantization or pruning costs too much accuracy | Medium | Use QAT rather than post-training quantization; keep the first layer's weights or accumulator wider; prune iteratively with fine-tuning. |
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

---

## 10. Stretch goals

- **Distance 5:** 120 inputs. Needs much more training data and a larger network; a CNN or a per-round recurrent model is likely needed.
- **Streaming / sliding-window decoding:** consume one syndrome round per cycle and commit corrections for older rounds, which is closer to a real control system.
- **LogicNets-style mapping:** limit each neuron's fan-in so the whole neuron becomes a few LUTs, for extreme throughput.
- **Binarized or ternary weights:** neurons reduce to popcounts.
- **Robustness:** generalization to unseen *p*, other noise models (SI1000, biased noise), or public experimental surface-code datasets (Google Quantum AI has released syndrome data from its surface-code experiments).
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
