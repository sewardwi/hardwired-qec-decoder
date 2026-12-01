# Running Vivado on a cloud Linux VM

**Decision (2026-11-30):** Vivado and Vitis HLS will run on a rented x86-64 Linux VM in the cloud. Set it up when Phase 4 Track A starts, not before: nothing earlier in the [plan](PLAN.md) needs it.

## Why

- Vivado and Vitis only run on x86-64 Linux or Windows. This Mac is Apple Silicon, and no physical x86 Linux machine is available.
- AMD supports this setup, so debugging time goes into the design, not into keeping Vivado running under emulation.
- This project's builds take minutes, so the cost is small (see [Cost](#cost)).
- It keeps a large install off the Mac's disk.

## What runs where

| On the Mac | On the VM |
|---|---|
| All Python: Stim, training, Brevitas, hls4ml conversion and C++ emulation | Vitis HLS synthesis of hls4ml projects (Phase 4, Track A) |
| Track B: Verilog generation, Verilator/Icarus, Yosys | Vivado synthesis, place and route, and bitstreams (Phase 5) |
| Reading reports, and loading bitstreams onto the board | |

The VM only needs AMD's tools, not the project's Python environment.

## VM spec

| | |
|---|---|
| CPU | x86-64 (Intel or AMD). **Not** ARM: no AWS Graviton, Google Axion, Azure Cobalt, or Ampere instances |
| Size | 4 vCPUs, 16 GB RAM, e.g. AWS `m7i.xlarge`, Google Cloud `e2-standard-4`, Azure `Standard_D4s_v5` |
| Disk | About 120 GB SSD |
| OS | Ubuntu 22.04 LTS. Confirm it's on the supported list for your Vivado version (AMD's UG973) |
| Provider | Whichever gives you credits, e.g. Google Cloud's free trial, Azure for Students, or AWS new-account credits. Offers change, so check current terms |

## Tool version: 2024.1

- hls4ml 1.3.1, the version in `uv.lock`, builds with `vitis-run --tcl build_prj.tcl --mode hls`. On Linux it refuses to build if `vitis-run` isn't on `PATH`. `vitis-run` is part of AMD's Vitis Unified flow, which started in 2023.2.
- hls4ml's [status page](https://fastmachinelearning.org/hls4ml/intro/status.html) lists Vitis HLS 2022.2–2024.1 as tested.
- That leaves 2023.2–2024.1. Use **2024.1**, unless hls4ml's tested range has moved by the time you set up.
- Edition: **Vivado ML Standard**, which is free and covers the Artix-7 (Arty A7) and Zynq-7020 (PYNQ-Z2). Select only the Artix-7 and Zynq-7000 device families to keep the install small.
- After installing, `vitis-run --version` must work. If the Vivado install doesn't provide `vitis-run`, install the Vitis product instead (it includes Vivado), with the same device selection.

## Setup

These steps follow AMD's batch-install instructions (UG973) for 2024.x and **haven't been run yet**. Check them against UG973 for the version you install.

1. **Re-check the version.** Look at hls4ml's status page and the hls4ml version in `uv.lock`, and settle the Vitis version before downloading anything.
2. **Create the VM** with an SSH key. Set a budget alert in the provider's billing console first.
3. **Download AMD's Linux web installer on the Mac** (`FPGAs_AdaptiveSoCs_Unified_2024.1_*_Lin64.bin`). It needs a free AMD account and an export-compliance form. Copy it to the VM with `scp`.
4. **Install system packages.** `libtinfo5` avoids a known installer hang at "Generating installed device list":

   ```sh
   sudo apt update && sudo apt install -y libtinfo5 libncurses5 build-essential
   ```
5. **Extract the installer, log in, and generate an install config:**

   ```sh
   chmod +x FPGAs_AdaptiveSoCs_Unified_2024.1_*_Lin64.bin
   ./FPGAs_AdaptiveSoCs_Unified_2024.1_*_Lin64.bin --keep --noexec --target ~/xinstaller
   cd ~/xinstaller
   ./xsetup -b AuthTokenGen   # log in with your AMD account
   ./xsetup -b ConfigGen      # pick the product and edition; writes ~/.Xilinx/install_config.txt
   ```

   Edit `~/.Xilinx/install_config.txt` so it includes Vitis HLS and only the Artix-7 and Zynq-7000 devices.
6. **Install.** Run the installer without `sudo`, so it finds the login token in your home directory:

   ```sh
   sudo mkdir -p /tools/Xilinx && sudo chown "$USER" /tools/Xilinx
   ./xsetup --agree XilinxEULA,3rdPartyEULA --batch Install --config ~/.Xilinx/install_config.txt
   ```
7. **Make an environment script.** Create `~/xenv.sh` that sources each installed tool's `settings64.sh`, for example `/tools/Xilinx/Vivado/2024.1/settings64.sh` plus the one for Vitis HLS or Vitis. Ubuntu's default `~/.bashrc` skips everything for non-interactive shells, so commands sent with `ssh qec-vm '...'` won't see settings added there. Source this script explicitly instead. Then check:

   ```sh
   source ~/xenv.sh && vivado -version && vitis-run --version
   ```
8. **Smoke test** with the workflow below: a toy hls4ml project from the Mac should synthesize on the VM, and its report should read back on the Mac.
9. **Stop the VM.** Optionally, snapshot the disk first so you can recreate the VM without reinstalling.

## Workflow

On the Mac, add an SSH alias to `~/.ssh/config`:

```
Host qec-vm
    HostName <VM external IP>
    User <your VM user>
    IdentityFile ~/.ssh/<your key>
```

The external IP usually changes each time the VM restarts. Either update `HostName`, or reserve a static IP (a few dollars a month).

### Phase 4, Track A: hls4ml project → Vitis HLS

1. On the Mac, write the project. `hls_model.write()` puts it in the model's output directory, e.g. `hw/hls/<name>/`.
2. Choose the steps in `<project>/build_opt.tcl`. `write()` creates it with `csim 1, synth 1, cosim 1, validation 1, export 0, vsynth 0`.
   - `synth 1` gives latency, II and estimated resources.
   - `export 1` packages the Verilog/IP.
   - `vsynth 1` adds a Vivado synthesis run for more accurate resource counts.
3. Copy the project over, run it, and copy it back. The middle command is exactly what hls4ml's `build()` runs:

   ```sh
   rsync -az hw/hls/<name>/ qec-vm:hls/<name>/
   ssh qec-vm 'source ~/xenv.sh && cd hls/<name> && vitis-run --tcl build_prj.tcl --mode hls'
   rsync -az qec-vm:hls/<name>/ hw/hls/<name>/
   ```
4. Read the results on the Mac:

   ```python
   import hls4ml
   hls4ml.report.read_vivado_report("hw/hls/<name>")   # latency (cycles), II, resource estimates
   ```

For builds longer than a few minutes, run them inside `tmux` on the VM so a dropped connection doesn't kill them.

### Phase 5: Vivado → bitstream

1. Copy the RTL, constraints and Tcl scripts to the VM, and run Vivado in batch mode:

   ```sh
   rsync -az hw/ qec-vm:hw/
   ssh qec-vm 'source ~/xenv.sh && cd hw/synth && vivado -mode batch -source <script>.tcl'
   ```
2. Copy back only the outputs (reports and the `.bit` file), so the VM's copies don't overwrite newer files on the Mac.
3. Load the bitstream from the Mac:
   - **Arty A7:** `openFPGALoader -b <board> <design>.bit`. List board names with `openFPGALoader --list-boards`.
   - **PYNQ-Z2:** copy the `.bit` and `.hwh` files to the board over the network, and load them in Python with `pynq.Overlay`.

## Cost

- **Compute:** roughly $0.15–0.20 an hour while the VM runs (4 vCPUs, 16 GB, on-demand pricing).
- **Disk:** roughly $5–12 a month for 120 GB, billed even while the VM is stopped.
- **Estimate for this project:** a few dozen build hours over a couple of months comes to about $15–30, before credits.

Rules:

- **Stop the VM after every session.** Logging out doesn't stop the billing.
- Keep the budget alert from setup step 2.
- When the project is done, delete the VM, its disk, and any snapshots or reserved IPs.
- Spot (preemptible) instances cost much less and are fine for builds that take minutes, but the provider can shut them down without warning.

## If the cloud doesn't work out

1. **University lab machines or remote desktops** with Vivado installed, if your department has them.
2. **Vivado in Docker under Rosetta on the Mac.** Docker Desktop and Rosetta are already installed. There are two community setups: [vivado-docker](https://github.com/filmil/vivado-docker/) and [vivado-on-silicon-mac](https://github.com/ichi4096/vivado-on-silicon-mac). The second lists Vivado 2021.1–2023.2, so with hls4ml 1.3.1 only 2023.2 would work. This route is unofficial, Vitis HLS under Rosetta is unproven, and it uses a large share of the Mac's free disk.
3. **Skip Vivado.** Track B plus Yosys and nextpnr with an ECP5 board runs entirely on the Mac. You'd lose Track A and the Xilinx boards.
