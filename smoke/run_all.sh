#!/usr/bin/env bash
# Phase 0 toolchain smoke tests. Run from anywhere: smoke/run_all.sh
# Build output goes to smoke/build/ (gitignored). Stops at the first failure.
# The Stim + PyMatching smoke test is reference/baseline_numbers.py (slower; not run here).
set -euo pipefail
cd "$(dirname "$0")/.."
BUILD=smoke/build
mkdir -p "$BUILD"

step() { printf '\n=== %s\n' "$*"; }
fail() { echo "FAIL: $*" >&2; exit 1; }

step "Tools on PATH"
for tool in uv verilator iverilog vvp yosys openFPGALoader; do
    command -v "$tool" >/dev/null || fail "$tool not found (see README: Setup)"
done
if [[ "$(uname)" == Darwin ]]; then
    tools/macos/g++ --version | sed -n 1p
fi
verilator --version
iverilog -V 2>&1 | sed -n 1p
yosys -V
openFPGALoader --Version 2>&1 | sed -n 1p

step "Verilator: lint counter.v"
verilator --lint-only -Wall smoke/counter.v
echo "PASS: verilator lint, no warnings"

step "Verilator: build and simulate counter.v"
verilator -Wall --cc --exe --build -j 0 --Mdir "$BUILD/verilator" -o counter_sim \
    smoke/counter.v smoke/counter_tb.cpp >"$BUILD/verilator_build.log" 2>&1 \
    || { cat "$BUILD/verilator_build.log"; fail "verilator build"; }
"$BUILD/verilator/counter_sim"

step "Icarus: simulate counter.v"
iverilog -g2012 -Wall -o "$BUILD/counter_tb.vvp" smoke/counter.v smoke/counter_tb.v
vvp -n "$BUILD/counter_tb.vvp" | tee "$BUILD/icarus.log"
grep -q '^PASS' "$BUILD/icarus.log" || fail "icarus"

step "Yosys: synthesize counter.v for Xilinx 7-series"
yosys -q -p "read_verilog -sv smoke/counter.v; synth_xilinx -top counter -family xc7; tee -o $BUILD/yosys_stat.txt stat"
sed -n '/ cells$/,$p' "$BUILD/yosys_stat.txt"
grep -q 'FDRE' "$BUILD/yosys_stat.txt" || fail "yosys: expected 7-series flip-flops (FDRE) in the netlist"
echo "PASS: yosys synth_xilinx"

step "openFPGALoader: board definitions"
boards=$(openFPGALoader --list-boards 2>&1)
for board in arty_a7_35t arty_a7_100t pynq_z2; do
    grep -q "^$board " <<<"$boards" || fail "openFPGALoader has no board '$board'"
done
echo "PASS: openFPGALoader knows arty_a7_35t, arty_a7_100t, pynq_z2"

step "PyTorch: train a toy model"
uv run python smoke/torch_toy.py

step "hls4ml: convert, compile, and emulate toy models"
hls_path=$PATH
[[ "$(uname)" == Darwin ]] && hls_path="$PWD/tools/macos:$PATH"   # hls4ml needs GCC, not Apple clang
hls_rc=0
PATH="$hls_path" uv run python smoke/hls4ml_toy.py >"$BUILD/hls4ml.log" 2>&1 || hls_rc=$?
grep -E '^(g\+\+ on PATH|hls4ml |PyTorch route|QONNX route|PASS|FAIL)' "$BUILD/hls4ml.log" || true
if [[ $hls_rc -ne 0 ]]; then
    tail -n 40 "$BUILD/hls4ml.log"
    fail "hls4ml (full log: $BUILD/hls4ml.log)"
fi

printf '\nAll Phase 0 smoke tests passed.\n'
