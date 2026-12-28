"""Phase 4 Track B: verify the generated Verilog against the golden model, and synthesize it.

The chosen model (results/<noise>/golden/weights.json; its RTL is committed as
hw/rtl/qec_decoder.v, made by hw/gen_rtl.py):
  1. the committed RTL is exactly what the generator makes now
  2. verilator --lint-only -Wall reports nothing
  3. Verilator testbench, every output checked against the golden truth table: the Phase 3
     vectors, all 2^24 inputs back to back, and a random stream with gaps in in_valid and
     resets (which also checks the latency, cycle by cycle)
  4. Icarus testbench on the vectors, with gaps in in_valid, checking each output's latency

The same model with --split (partial sums registered: one more stage per layer), and every
other model Phase 3 kept: steps 2-3 (all inputs, and the random stream).

Every design is then synthesized with Yosys: LUT, FF, carry and DSP counts for Artix-7
(synth_xilinx, plus a variant that keeps sums on the carry chain; see qecdec.hwtools),
iCE40 and ECP5, and the logic depth in LUT levels. These are estimates before place and
route: there's no Fmax yet.

Writes to --out-dir (default results/<noise>/rtl/):
  rtl_designs.csv   one row per design: verification, accuracy (from Phase 3), synthesis
  rtl_check.json    the run record: settings, tool versions, machine, git, every result
  rtl_cost.png      accuracy vs. real LUT counts, and LUT counts vs. the Phase 3 cost proxy

    uv run scripts/rtl_check.py                  # ~2.5 h on a 10-core Mac; minutes once
                                                 # Yosys results are cached
    uv run scripts/rtl_check.py --only-chosen    # just the chosen model, ~2 min
"""

import argparse
import csv
import datetime
import json
import math
import os
import platform
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator  # noqa: E402

from qecdec import hwtools as hw  # noqa: E402
from qecdec.data import EXPERIMENTS  # noqa: E402
from qecdec.golden import GoldenModel  # noqa: E402
from qecdec.rtl import REPO, generate_file  # noqa: E402
from qecdec.sim import DEFAULT_NOISE, NOISE_LABELS, NOISE_MODELS  # noqa: E402

TARGETS = ("xc7", "xc7-carry", "ice40", "ecp5")
# Logic capacity of the boards in docs/PLAN.md (LUT6 for Xilinx, LUT4 for Lattice).
BOARDS = {
    "xc7": {"Arty A7-35T (XC7A35T)": 20_800, "PYNQ-Z2 (XC7Z020)": 53_200,
            "Arty A7-100T (XC7A100T)": 63_400},
    "ice40": {"iCE40 UP5K": 5_280, "iCE40 HX8K": 7_680},
    "ecp5": {"ECP5 LFE5U-25F": 24_288, "ECP5 LFE5U-45F": 43_848, "ECP5 LFE5U-85F": 83_640},
}
# The Phase 3 headline candidates (docs/PLAN.md, Phase 3, "Open: the headline model").
# The headline candidates labeled in the plot (docs/PLAN.md, Phase 4); "(chosen)" is added
# to whichever is quant.json's choice.
CANDIDATES = {
    "w32x3-p0.3-w4a3-sp70": "32×3 w4a3, 70% pruned",
    "w32x3-p0.3-w4a3-sp60": "32×3 w4a3, 60%",
    "w32x3-p0.3-w6a4-sp60": "32×3 w6a4, 60%",
    "w32x3-p0.3-w6a4-sp50": "32×3 w6a4, 50%",
    "w16x3-mix0.05-0.5-w8a6": "16×3 w8a6 (lossless)",
}
PARENT_COLORS = ("#257de0", "#f47230", "#00b894")  # same as the Phase 3 plots
PARENT_MARKERS = ("o", "s", "^")
TEXT, TEXT_2, GRID, AXIS = "#191919", "#666666", "#e8e8e8", "#9a9a9a"


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--noise", choices=NOISE_MODELS, default=DEFAULT_NOISE)
    ap.add_argument("--split", type=int, default=8,
                    help="partial-sum size for the chosen model's split variant")
    ap.add_argument("--stream-cycles", type=int, default=2_000_000)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--only-chosen", action="store_true")
    ap.add_argument("--runs-dir", type=Path, help="default runs/rtl/<noise> (not committed)")
    ap.add_argument("--out-dir", type=Path, help="default results/<noise>/rtl")
    args = ap.parse_args()
    args.runs_dir = args.runs_dir or REPO / "runs" / "rtl" / args.noise
    args.out_dir = args.out_dir or REPO / "results" / args.noise / "rtl"
    return args


def git_state() -> dict:
    def git(*a):
        return subprocess.run(["git", *a], capture_output=True, text=True, cwd=REPO).stdout.strip()
    return {"commit": git("rev-parse", "HEAD") or None, "dirty": bool(git("status", "--porcelain"))}


def suffix(model: str, noise: str) -> str:
    return model.removeprefix(f"d3-{noise}-")


def verify(d: dict, args) -> dict:
    """Lint, truth table, Verilator testbench (and Icarus for the chosen model)."""
    t0 = time.time()
    rtl, work = d["rtl"], d["work"]
    out = {"lint": "clean"}
    hw.lint(rtl)
    golden = GoldenModel.load(d["golden"])
    table = work / "truth_table.bin"
    table.write_bytes(golden.truth_table().tobytes())
    tb = hw.build_tb(rtl, work / "verilator")
    lat = d["info"]["latency"]
    out["exhaustive"] = hw.run_tb(tb, table, lat, "exhaustive")
    out["stream"] = hw.run_tb(tb, table, lat, "stream", args.stream_cycles, 1)
    if d["full"]:
        gdir = REPO / "results" / args.noise / "golden"
        out["vectors"] = hw.run_tb(tb, table, lat, "vectors", gdir / "inputs.hex",
                                   gdir / "expected_flip.hex")
        out["icarus"] = hw.run_icarus(rtl, gdir / "inputs.hex", gdir / "expected_flip.hex", lat,
                                      d["info"]["n_inputs"], work / "icarus")
    out["seconds"] = round(time.time() - t0, 1)
    return out


def synthesize(d: dict, target: str) -> dict:
    t0 = time.time()
    if target == "depth":
        return {"depth": hw.logic_depth(d["rtl"], d["work"] / "yosys"),
                "seconds": round(time.time() - t0, 1)}
    r = hw.synth(d["rtl"], target, d["work"] / "yosys")
    r["seconds"] = round(time.time() - t0, 1)
    return r


def style(ax) -> None:
    ax.grid(True, which="major", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=TEXT_2, labelsize=8.5)


def _r2_loglog(xs, ys) -> float:
    lx = [math.log(x) for x in xs]
    ly = [math.log(y) for y in ys]
    mx, my = sum(lx) / len(lx), sum(ly) / len(ly)
    sxy = sum((a - mx) * (b - my) for a, b in zip(lx, ly))
    sxx = sum((a - mx) ** 2 for a in lx)
    syy = sum((b - my) ** 2 for b in ly)
    return sxy * sxy / (sxx * syy)


def plot(rows: list[dict], parents: list[str], noise: str, path: Path) -> None:
    """Accuracy vs. Artix-7 LUTs; then LUTs vs. the Phase 3 cost proxy, and vs. BOPs."""
    colors = dict(zip(parents, PARENT_COLORS))
    markers = dict(zip(parents, PARENT_MARKERS))
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 4.9), dpi=200,
                                        gridspec_kw={"width_ratios": [1.5, 1, 1]})
    fig.patch.set_facecolor("white")
    plain = [r for r in rows if not r["split"]]
    split = next((r for r in rows if r["split"]), None)
    chosen = next(r for r in rows if r["design"] == "chosen")

    # Left: accuracy vs. LUTs.
    ax1.axhline(1.0, color=TEXT, lw=1.5, zorder=2)
    ax1.annotate("PyMatching", (0.01, 1.0), xycoords=("axes fraction", "data"), xytext=(0, 3),
                 textcoords="offset points", va="bottom", fontsize=8.5, color=TEXT)
    for r in plain:
        ax1.plot(r["xc7_lut"], r["ler_ratio"], ls="none", marker=markers[r["parent"]], ms=6.5,
                 color=colors[r["parent"]], mec="white", mew=0.8, zorder=3)
    if split:
        ax1.plot(split["xc7_lut"], split["ler_ratio"], ls="none", marker="D", ms=6,
                 mfc="white", mec=TEXT, mew=1.2, zorder=4)
    ax1.plot(chosen["xc7_lut"], chosen["ler_ratio"], ls="none", marker="o", ms=15, mfc="none",
             mec=TEXT, mew=1.2, zorder=5)
    ax1.set_xscale("log")
    ticks = [t for t in (3000, 5000, 10000, 20000, 50000, 100000)
             if min(r["xc7_lut"] for r in rows) / 1.6 <= t <= max(r["xc7_lut"] for r in rows) * 1.6]
    ax1.set_xticks(ticks)
    ax1.xaxis.set_minor_formatter(FuncFormatter(lambda x, _: ""))
    # Labels for the headline candidates, stacked in the empty upper right, with leader lines;
    # ordered top to bottom like their points, so the lines don't cross.
    cands = sorted((r for r in plain if r["candidate"]), key=lambda r: -r["ler_ratio"])
    for n, r in enumerate(cands):
        text = r["candidate"] + f": {r['xc7_lut']:,} LUTs"
        ax1.annotate(text, (r["xc7_lut"], r["ler_ratio"]), xytext=(0.56, 0.9 - 0.085 * n),
                     textcoords="axes fraction", fontsize=7.5, color=TEXT, va="center",
                     bbox={"fc": "white", "ec": "none", "alpha": 0.85, "pad": 1}, zorder=6,
                     arrowprops={"arrowstyle": "-", "color": TEXT_2, "lw": 0.7, "shrinkA": 1,
                                 "shrinkB": 4})
    ax1.set_xlabel("Artix-7 LUTs (Yosys synth_xilinx)", color=TEXT)
    ps = EXPERIMENTS[noise].target_ps
    ax1.set_ylabel(f"LER ÷ PyMatching LER\n(geometric mean, p = {ps[0] * 100:g}–"
                   f"{ps[-1] * 100:g}%)", color=TEXT)
    ax1.set_title("Accuracy vs. synthesized size", loc="left", fontsize=10.5, color=TEXT)
    handles = [Line2D([], [], ls="none", marker=markers[p], ms=6.5, color=colors[p],
                      label=f"from float {p.split('-w')[-1].split('-')[0].replace('x', '×')}")
               for p in parents if any(r["parent"] == p for r in plain)]
    handles.append(Line2D([], [], ls="none", marker="o", ms=11, mfc="none", mec=TEXT, mew=1.2,
                          label="chosen model"))
    if split:
        handles.append(Line2D([], [], ls="none", marker="D", ms=6, mfc="white", mec=TEXT,
                              mew=1.2, label=f"chosen, partial sums registered "
                                             f"(+{split['latency'] - chosen['latency']} cycles)"))
    leg = ax1.legend(handles=handles, loc="lower left", fontsize=7.5, frameon=False)
    for t in leg.get_texts():
        t.set_color(TEXT)

    # Middle and right: what predicts the LUT count.
    for ax, key, label in ((ax2, "cost_proxy", "Phase 3 cost proxy:\nnonzero weights × weight bits"),
                           (ax3, "bops", "bit operations (BOPs): nonzero weights\n× weight "
                                         "bits × input bits")):
        for r in plain:
            c, m = colors[r["parent"]], markers[r["parent"]]
            ax.plot(r[key], r["xc7_lut"], ls="none", marker=m, ms=6, color=c, mec="white",
                    mew=0.8, zorder=3)
            ax.plot(r[key], r["xc7-carry_lut"], ls="none", marker=m, ms=5.5, mfc="white",
                    mec=c, mew=1.0, zorder=3)
        r2 = _r2_loglog([r[key] for r in plain], [r["xc7_lut"] for r in plain])
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(label, color=TEXT)
        ax.set_title(f"LUTs vs. {'the cost proxy' if key == 'cost_proxy' else 'BOPs'}: "
                     f"R² = {r2:.2f} (log-log)", loc="left", fontsize=10, color=TEXT)
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
            axis.set_minor_formatter(FuncFormatter(lambda x, _: ""))
    ax2.set_ylabel("Artix-7 LUTs", color=TEXT)
    leg = ax3.legend(handles=[
        Line2D([], [], ls="none", marker="^", ms=6, color=TEXT_2, label="filled: synth_xilinx"),
        Line2D([], [], ls="none", marker="^", ms=5.5, mfc="white", mec=TEXT_2, mew=1.0,
               label="hollow: sums on the carry chain")], loc="upper left", fontsize=7.5,
        frameon=False)
    for t in leg.get_texts():
        t.set_color(TEXT)
    for ax in (ax1, ax2, ax3):
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}"))
        style(ax)
    for ax in (ax2, ax3):
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}"))
    fig.suptitle(f"Generated Verilog for Phase 3's kept models: d = 3, {NOISE_LABELS[noise]}",
                 x=0.01, ha="left", fontsize=11.5, color=TEXT)
    fig.text(0.01, 0.01, "Yosys estimates before place and route; Vivado's own mapping will "
             "differ. Every design matches its golden model on all 2^24 inputs.",
             fontsize=7.5, color=TEXT_2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def main() -> int:
    args = parse_args()
    git = git_state()
    start = time.time()
    noise = args.noise
    qdir = REPO / "results" / noise / "quant"
    quant = json.loads((qdir / "quant.json").read_text())
    summary = {r["model"]: r for r in csv.DictReader((qdir / "quant_models.csv").open())}
    parents = [Path(p).stem.removeprefix("nn_float_") for p in quant["parents"]]
    chosen = quant["chosen"]
    golden_path = REPO / "results" / noise / "golden" / "weights.json"
    if json.loads(golden_path.read_text())["model"] != chosen:
        sys.exit(f"{golden_path} isn't the chosen model {chosen}; run scripts/golden_check.py")

    # The committed RTL must be what the generator makes now.
    committed = REPO / "hw" / "rtl" / "qec_decoder.v"
    args.runs_dir.mkdir(parents=True, exist_ok=True)
    fresh = generate_file(golden_path, args.runs_dir / "committed-check")
    if not committed.exists() or committed.read_text() != fresh.verilog:
        sys.exit(f"{committed} is out of date: run uv run hw/gen_rtl.py")
    print(f"Chosen model {chosen}: {committed.relative_to(REPO)} is up to date", flush=True)

    designs = [{"label": "chosen", "model": chosen, "golden": golden_path, "split": 0,
                "full": True},
               {"label": f"chosen-split{args.split}", "model": chosen, "golden": golden_path,
                "split": args.split, "full": False}]
    if not args.only_chosen:
        designs += [{"label": suffix(m, noise), "model": m, "golden": qdir / "models" / f"{m}.json",
                     "split": 0, "full": False} for m in quant["kept"] if m != chosen]
    for d in designs:
        d["work"] = args.runs_dir / d["label"]
        design = generate_file(d["golden"], d["work"], split=d["split"])
        d["rtl"], d["info"] = d["work"] / "qec_decoder.v", design.info

    print(f"Verifying and synthesizing {len(designs)} designs ({len(TARGETS)} Yosys targets "
          f"each), {args.workers} at a time", flush=True)
    with ThreadPoolExecutor(args.workers) as ex:
        ver = {d["label"]: ex.submit(verify, d, args) for d in designs}
        syn = {(d["label"], t): ex.submit(synthesize, d, t)
               for d in designs for t in (*TARGETS, "depth")}
        failed = False
        for d in designs:
            try:
                d["verify"] = ver[d["label"]].result()
                e = d["verify"]["exhaustive"]
                print(f"  {d['label']}: lint clean, {e['checked']:,} inputs match the golden "
                      f"model, stream OK ({d['verify']['seconds']:.0f} s)", flush=True)
            except hw.ToolError as err:
                failed = True
                d["verify"] = {"error": str(err)[-2000:]}
                print(f"  {d['label']}: FAILED\n{err}", flush=True)
        for d in designs:
            d["synth"] = {t: syn[d["label"], t].result() for t in (*TARGETS, "depth")}

    rows = []
    for d in designs:
        s, info = summary[d["model"]], d["info"]
        cand = CANDIDATES.get(suffix(d["model"], noise)) if not d["split"] else None
        if cand and d["model"] == chosen:
            cand += " (chosen)"
        r = {"design": d["label"], "model": d["model"], "parent": s["parent"],
             "candidate": cand or "", "split": d["split"], "latency": info["latency"],
             "verified": "error" not in d["verify"],
             "inputs_checked": d["verify"].get("exhaustive", {}).get("checked", 0),
             "weight_bits": int(s["weight_bits"]), "act_bits": int(s["act_bits"]),
             "sparsity": float(s["sparsity"]), "cost_proxy": int(float(s["cost_proxy"])),
             "bops": int(float(s["bops"])),
             "nonzero_weights": int(s["nonzero_weights"]),
             "ler_ratio": float(s["target_ratio_geomean"]),
             "ler_ratio_p0.2": float(s["ratio_p0.2"]), "ler_ratio_p0.3": float(s["ratio_p0.3"])}
        for t in TARGETS:
            for k in ("lut", "ff", "carry", "dsp"):
                r[f"{t}_{k}"] = d["synth"][t][k]
        r["depth_lut6"] = d["synth"]["depth"]["depth"]
        rows.append(r)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "rtl_designs.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows({k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in r.items()}
                    for r in rows)
    plot(rows, parents, noise, args.out_dir / "rtl_cost.png")
    elapsed = time.time() - start
    record = {
        "script": "scripts/rtl_check.py",
        "argv": sys.argv[1:],
        "settings": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "noise": noise,
        "chosen": chosen,
        "committed_rtl": str(committed.relative_to(REPO)),
        "committed_rtl_up_to_date": True,
        "boards": BOARDS,
        "designs": [{k: (str(v.relative_to(REPO)) if isinstance(v, Path) else v)
                     for k, v in d.items() if k not in ("rtl", "work")} for d in designs],
        "tools": hw.tool_versions(),
        "machine": {"platform": platform.platform(), "arch": platform.machine(),
                    "cpu_count": os.cpu_count()},
        "git": git,
        "finished": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "wall_seconds": round(elapsed, 1),
        "passed": not failed,
    }
    (args.out_dir / "rtl_check.json").write_text(json.dumps(record, indent=1) + "\n")

    print(f"\nDone in {elapsed / 60:.1f} min. Wrote {args.out_dir.relative_to(REPO)}/\n")
    print(f"{'design':<34}{'BOPs':>8}{'LER÷PM':>8}{'lat':>5}{'xc7 LUT':>9}{'FF':>6}"
          f"{'carry-chain LUT':>16}{'ice40':>7}{'ecp5':>7}{'depth':>6}")
    for r in sorted(rows, key=lambda r: r["xc7_lut"]):
        print(f"{r['design']:<34}{r['bops']:>8,}{r['ler_ratio']:>8.3f}{r['latency']:>5}"
              f"{r['xc7_lut']:>9,}{r['xc7_ff']:>6,}{r['xc7-carry_lut']:>16,}"
              f"{r['ice40_lut']:>7,}{r['ecp5_lut']:>7,}{r['depth_lut6']:>6}")
    c = rows[0]
    # An ECP5 carry cell (CCU2C) takes a slice's two LUT4s; an iCE40 carry shares its LUT's cell.
    used = {"xc7": c["xc7_lut"], "ice40": c["ice40_lut"], "ecp5": c["ecp5_lut"] + 2 * c["ecp5_carry"]}
    util = ", ".join(f"{b} {used[t] / cap:.0%}" for t in BOARDS for b, cap in BOARDS[t].items())
    print(f"\nChosen model: {c['xc7_lut']:,} LUTs and {c['xc7_ff']} FFs on Artix-7. Logic used, "
          f"by board: {util} (above ~80% a design rarely places and routes).")
    if failed:
        print("\nFAILED: see above")
        return 1
    print("PASS: every design matches its golden model on every input")
    return 0


if __name__ == "__main__":
    sys.exit(main())
