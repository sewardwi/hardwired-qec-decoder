"""Run the HDL tools on generated RTL: Verilator (lint, testbench), Icarus, Yosys.

These wrap the command-line tools (installed with Homebrew on the Mac, apt in CI), so the
tests and `scripts/rtl_check.py` share one way of calling them. Each function raises
`ToolError` with the tool's output if it fails.
"""

import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path

HW = Path(__file__).resolve().parent.parent / "hw"
TB_CPP = HW / "tb" / "tb_qec_decoder.cpp"
TB_V = HW / "tb" / "tb_qec_decoder.v"


class ToolError(RuntimeError):
    pass


def have(tool: str) -> bool:
    return shutil.which(tool) is not None


def _run(cmd: list[str], cwd: Path | None = None, timeout: float | None = None) -> str:
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout)
    out = r.stdout + r.stderr
    if r.returncode != 0:
        raise ToolError(f"{' '.join(map(str, cmd))} failed ({r.returncode}):\n{out[-4000:]}")
    return out


def tool_versions() -> dict:
    versions = {}
    for tool, args, pick in [("verilator", ["--version"], lambda s: s.split()[1]),
                             ("iverilog", ["-V"], lambda s: s.splitlines()[0]),
                             ("yosys", ["-V"], lambda s: s.split()[1])]:
        if have(tool):
            r = subprocess.run([tool, *args], capture_output=True, text=True)
            versions[tool] = pick(r.stdout or r.stderr).strip()
    return versions


# --- Verilator ---------------------------------------------------------------------------

def lint(rtl: Path) -> str:
    """`verilator --lint-only -Wall`. Any warning is an error."""
    return _run(["verilator", "--lint-only", "-Wall", str(rtl)])


def build_tb(rtl: Path, build_dir: Path) -> Path:
    """Compile the C++ testbench against the RTL; returns the executable."""
    build_dir = Path(build_dir)
    build_dir.mkdir(parents=True, exist_ok=True)
    _run(["verilator", "--cc", "--exe", "--build", "-j", "0", "-O3", "--x-assign", "fast",
          "--x-initial", "fast", "--top-module", "qec_decoder", "-Wno-fatal",
          "--Mdir", str(build_dir), "-o", "tb", "-CFLAGS", "-O2 -std=c++17",
          str(Path(rtl).resolve()), str(TB_CPP)], timeout=900)
    return build_dir / "tb"


def run_tb(binary: Path, table: Path, latency: int, mode: str, *args) -> dict:
    """Run one testbench mode; returns the parsed PASS line. Raises ToolError on FAIL."""
    out = _run([str(binary), str(table), str(latency), mode, *map(str, args)], timeout=3600)
    last = out.strip().splitlines()[-1]
    if not last.startswith("PASS"):
        raise ToolError(out)
    fields = dict(kv.split("=") for kv in last.split()[2:])
    return {"mode": mode, **{k: int(v) for k, v in fields.items()}}


# --- Icarus ------------------------------------------------------------------------------

def run_icarus(rtl: Path, inputs_hex: Path, expected_hex: Path, latency: int, n_det: int,
               build_dir: Path, vcd: Path | None = None, gap_seed: int = 1) -> dict:
    """Icarus Verilog testbench on the $readmemh vectors, with gaps in in_valid."""
    build_dir = Path(build_dir)
    build_dir.mkdir(parents=True, exist_ok=True)
    n = sum(1 for line in Path(inputs_hex).read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("//"))
    sim = build_dir / "tb_icarus.vvp"
    _run(["iverilog", "-g2005", "-Wall", f"-Ptb_qec_decoder.N_DET={n_det}", "-o", str(sim),
          str(TB_V), str(rtl)])
    args = ["vvp", "-n", str(sim), f"+inputs={inputs_hex}", f"+expected={expected_hex}",
            f"+n={n}", f"+latency={latency}", f"+seed={gap_seed}"]
    if vcd:
        args.append(f"+vcd={vcd}")
    out = _run(args, timeout=3600)
    m = re.search(r"PASS checked=(\d+) cycles=(\d+)", out)
    if not m:
        raise ToolError(out)
    return {"mode": "icarus vectors", "checked": int(m[1]), "cycles": int(m[2])}


# --- Yosys -------------------------------------------------------------------------------

# Yosys's default flows merge each long sum into one multi-operand adder ($macc) and build it
# from LUT-based full adders. "xc7-carry" keeps sums as two-input adders on the carry chain
# instead (alumacc -macc-only), the other way an FPGA tool can build them; the two bracket
# what Vivado's own mapping might do.
_XC7_CARRY = """synth_xilinx -family xc7 -top qec_decoder -flatten -run :coarse
techmap -map +/cmp2lut.v -map +/cmp2lcu.v -D LUT_WIDTH=6
alumacc -macc-only
share
opt
memory -nomap
opt_clean
synth_xilinx -family xc7 -top qec_decoder -flatten -run map_memory:"""

SYNTH = {
    "xc7": "synth_xilinx -family xc7 -top qec_decoder -flatten",
    "xc7-carry": _XC7_CARRY,
    "ice40": "synth_ice40 -top qec_decoder",
    "ecp5": "synth_ecp5 -top qec_decoder",
}


def _cached(work_dir: Path, name: str, rtl: Path, script: str, compute):
    """Reuse a Yosys result if the RTL, the script and the Yosys version are unchanged."""
    key = hashlib.sha256("\0".join([Path(rtl).read_text(), script,
                                     tool_versions().get("yosys", "")]).encode()).hexdigest()
    cache = Path(work_dir) / f"{name}.cache.json"
    if cache.exists():
        hit = json.loads(cache.read_text())
        if hit.get("key") == key:
            return {**hit["result"], "cached": True}
    result = compute()
    cache.write_text(json.dumps({"key": key, "result": result}) + "\n")
    return result


def synth(rtl: Path, target: str, work_dir: Path) -> dict:
    """Synthesize with Yosys; returns cell counts grouped into LUTs, FFs, carry, DSP, other.
    Cached in work_dir by the RTL, the script and the Yosys version."""
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    return _cached(work_dir, f"synth_{target}", rtl, SYNTH[target],
                   lambda: _synth(rtl, target, work_dir))


def _synth(rtl: Path, target: str, work_dir: Path) -> dict:
    stat = work_dir / f"stat_{target}.json"
    script = work_dir / f"synth_{target}.ys"
    script.write_text(f"read_verilog {Path(rtl).resolve()}\n{SYNTH[target]}\n"
                      f"tee -q -o {stat.resolve()} stat -json\n")
    _run(["yosys", "-q", "-s", str(script)], timeout=3600)
    cells = json.loads(stat.read_text())["modules"]["\\qec_decoder"]["num_cells_by_type"]
    return {"target": target, **summarize_cells(cells), "cells": cells}


def logic_depth(rtl: Path, work_dir: Path) -> int:
    """Longest register-to-register path in 6-input LUTs (generic mapping: adders as LUT
    logic, no carry chains). A rough timing proxy until place and route gives real Fmax."""
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    script = "synth -flatten -top qec_decoder; abc -lut 6; opt_clean; ltp -noff"

    def compute():
        out = _run(["yosys", "-p", f"read_verilog {Path(rtl).resolve()}; {script}"],
                   timeout=3600)
        m = re.findall(r"Longest topological path in \S+ \(length=(\d+)\)", out)
        if not m:
            raise ToolError(out[-2000:])
        return {"depth": int(m[-1])}
    return _cached(work_dir, "depth", rtl, script, compute)["depth"]


def summarize_cells(cells: dict) -> dict:
    def total(match):
        return sum(v for k, v in cells.items() if match(k))
    return {
        "lut": total(lambda k: k.startswith("LUT") or k == "SB_LUT4" or k == "LUT4"),
        "ff": total(lambda k: k.startswith(("FD", "SB_DFF", "TRELLIS_FF"))),
        "carry": total(lambda k: k in ("CARRY4", "SB_CARRY", "CCU2C")),
        "dsp": total(lambda k: k.startswith(("DSP", "SB_MAC", "MULT"))),
        "bram": total(lambda k: k.startswith(("RAMB", "SB_RAM", "DP16KD"))),
    }
