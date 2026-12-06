"""Phase 1 deliverable: PyMatching LER vs. p for d = 3 and 5, via Sinter.

Writes, into --out-dir (default results/):
  baseline.csv       one row per (d, p): shots, failures, LER per shot and per round, 95% CIs
  baseline.json      the run's settings, package versions, machine, and git commit
  baseline_ler.png   LER vs. p, with the docs/PLAN.md §2 reference points overlaid

Then checks the Phase 1 exit criteria: every point that's also in the §2 table agrees with
it within error bars (|z| < 4), and the d=3 and d=5 curves cross between p = 0.5% and 1%.
Exits nonzero if either check fails.

    uv run scripts/baseline_sweep.py            # about half a minute on a 10-core Mac
"""

import argparse
import csv
import datetime
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pymatching  # noqa: E402
import sinter  # noqa: E402
import stim  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

from qecdec.baselines import PyMatchingDecoder  # noqa: E402
from qecdec.evaluate import LerResult, crossing_point, sweep, two_proportion_z  # noqa: E402
from qecdec.reference import REFERENCE_FAILURES, REFERENCE_SHOTS  # noqa: E402

Z_MAX = 4.0
CROSSING_RANGE = (0.005, 0.01)

# Colors: categorical slots 1-2 of the reference data-viz palette, plus text/grid inks.
SERIES = {3: "#257de0", 5: "#f47230"}
TEXT, TEXT_2, GRID, AXIS = "#191919", "#666666", "#e8e8e8", "#9a9a9a"


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ds", type=int, nargs="+", default=[3, 5])
    ap.add_argument("--ps", type=float, nargs="+",
                    default=[0.001, 0.002, 0.003, 0.005, 0.007, 0.01])
    ap.add_argument("--max-errors", type=int, default=10_000,
                    help="stop a point after this many logical failures (default 10000: ±2%%)")
    ap.add_argument("--max-shots", type=int, default=100_000_000)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--out-dir", type=Path, default=Path("results"))
    return ap.parse_args()


def git_state() -> dict:
    def git(*args):
        return subprocess.run(["git", *args], capture_output=True, text=True).stdout.strip()
    return {"commit": git("rev-parse", "HEAD") or None, "dirty": bool(git("status", "--porcelain"))}


def write_csv(results: list[LerResult], path: Path) -> None:
    rows = [r.row() for r in results]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_config(args: argparse.Namespace, git: dict, elapsed: float, path: Path) -> None:
    config = {
        "script": "scripts/baseline_sweep.py",
        "argv": sys.argv[1:],
        "settings": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "experiment": "stim surface_code:rotated_memory_z, rounds = d, all four noise knobs = p",
        "decoder": "PyMatching from detector_error_model(decompose_errors=True), via sinter",
        "seed": None,
        "seed_note": "Sinter takes no seed; rerunning reproduces within error bars, not exactly.",
        "versions": {"python": platform.python_version(), "stim": stim.__version__,
                     "pymatching": pymatching.__version__, "sinter": sinter.__version__,
                     "numpy": np.__version__},
        "machine": {"platform": platform.platform(), "arch": platform.machine(),
                    "cpu_count": os.cpu_count()},
        "git": git,
        "finished": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "wall_seconds": round(elapsed, 1),
    }
    path.write_text(json.dumps(config, indent=2) + "\n")


def plot(results: list[LerResult], crossing: float | None, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.8), dpi=200)
    fig.patch.set_facecolor("white")
    by_d = {d: [r for r in results if r.d == d] for d in sorted({r.d for r in results})}

    for d, rs in by_d.items():
        color = SERIES.get(d, TEXT_2)
        p = np.array([r.p for r in rs])
        ler = np.array([r.ler for r in rs])
        ci = np.array([r.ci for r in rs])
        ax.errorbar(p, ler, yerr=[ler - ci[:, 0], ci[:, 1] - ler], color=color, lw=1.5,
                    elinewidth=1, capsize=0, marker="o", ms=5.5, mec="white", mew=1,
                    label=f"d = {d} (rounds = {d})", zorder=3)
        ax.annotate(f"d = {d}", (p[-1], ler[-1]), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=9, color=TEXT)

    ref = sorted(REFERENCE_FAILURES.items())
    ax.plot([p for (_, p), _ in ref], [f / REFERENCE_SHOTS for _, f in ref], ls="none",
            marker="D", ms=6.5, mfc="none", mec=TEXT_2, mew=1, zorder=4,
            label="§2 reference (10⁶ shots each)")

    if crossing is not None:
        ax.axvline(crossing, color=TEXT_2, lw=1, ls=(0, (2, 3)), zorder=1)
        ax.annotate(f"curves cross at p ≈ {crossing:.2%}", (crossing, 0.98),
                    xycoords=("data", "axes fraction"), xytext=(-6, 0),
                    textcoords="offset points", ha="right", va="top", fontsize=8.5,
                    color=TEXT_2)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(sorted({r.p for r in results}))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x * 100:g}%"))
    ax.xaxis.set_minor_formatter(FuncFormatter(lambda x, _: ""))
    ax.set_xlabel("physical error rate p", color=TEXT)
    ax.set_ylabel("logical error rate per shot", color=TEXT)
    ax.set_title("PyMatching baseline: rotated memory-Z surface code, circuit-level noise",
                 loc="left", fontsize=10.5, color=TEXT, pad=10)
    ax.grid(True, which="major", color=GRID, lw=0.8)
    ax.grid(True, which="minor", color=GRID, lw=0.4, alpha=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=TEXT_2, labelsize=8.5)
    ax.margins(x=0.12)
    leg = ax.legend(loc="upper left", fontsize=8.5, frameon=False)
    for text in leg.get_texts():
        text.set_color(TEXT)
    fig.text(0.01, 0.01, "Error bars: 95% Wilson intervals (most are smaller than the markers).",
             fontsize=7.5, color=TEXT_2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def main() -> int:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    ps = sorted(args.ps)
    git = git_state()  # before writing any outputs, which would make the tree dirty

    start = time.time()
    results = sweep({"pymatching": PyMatchingDecoder}, ds=args.ds, ps=ps,
                    max_shots=args.max_shots, max_errors=args.max_errors,
                    num_workers=args.workers, print_progress=True)
    elapsed = time.time() - start

    by_dp = {(r.d, r.p): r for r in results}
    crossing = None
    if {3, 5} <= set(args.ds):
        crossing = crossing_point(ps, [by_dp[3, p].ler for p in ps], [by_dp[5, p].ler for p in ps])

    write_csv(results, args.out_dir / "baseline.csv")
    write_config(args, git, elapsed, args.out_dir / "baseline.json")
    plot(results, crossing, args.out_dir / "baseline_ler.png")

    print(f"\nSweep finished in {elapsed:.0f} s. Wrote {args.out_dir}/baseline.csv, "
          "baseline.json, baseline_ler.png\n")
    print(f"{'d':>2} {'p':>6}  {'shots':>10} {'failures':>8}  {'LER [95% CI]':<30} "
          f"{'§2 ref':>9} {'z':>6}")
    ok = True
    for r in results:
        lo, hi = r.ci
        ref_txt, z_txt = "", ""
        if (r.d, r.p) in REFERENCE_FAILURES:
            ref = REFERENCE_FAILURES[r.d, r.p]
            z = two_proportion_z(r.failures, r.shots, ref, REFERENCE_SHOTS)
            ok &= abs(z) < Z_MAX
            ref_txt, z_txt = f"{ref / REFERENCE_SHOTS:.3e}", f"{z:+.1f}"
        print(f"{r.d:>2} {r.p:>6.2%}  {r.shots:>10,} {r.failures:>8,}  "
              f"{r.ler:.3e} [{lo:.2e}, {hi:.2e}]   {ref_txt:>9} {z_txt:>6}")

    print(f"\nAgrees with the §2 table (|z| < {Z_MAX:g} at every shared point): "
          f"{'yes' if ok else 'NO'}")
    if crossing is not None:
        in_range = CROSSING_RANGE[0] < crossing < CROSSING_RANGE[1]
        ok &= in_range
        print(f"d=3 and d=5 curves cross at p ≈ {crossing:.2%} "
              f"({'inside' if in_range else 'OUTSIDE'} the expected 0.5%–1%)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
