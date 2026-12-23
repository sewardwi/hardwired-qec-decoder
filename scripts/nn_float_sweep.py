"""Phase 2 deliverable: the float MLP sweep, scored against PyMatching and the lookup table.

--noise picks the noise model (`qecdec.sim.NOISE_MODELS`; default si1000-cz-var), and with it the
test points, target range and training setups (`qecdec.data.EXPERIMENTS`). Trains every
model in the sweep: hidden widths × depths × two training setups, either a single p at the
top of the target range ("single") or an even mixture of p across the test range ("mix").
Runs train in parallel, one CPU thread each. Checkpoints are cached in --runs-dir (default
runs/nn_float/<noise>/, not committed) under a hash of their settings, so rerunning with
the same settings only re-evaluates.

Then scores every model, PyMatching, and the d=3 lookup table on the same fixed test shots
at each p (`qecdec.data.fixed_shots`) and writes, into --out-dir (default results/<noise>/):

  nn_float.csv         one row per (decoder, p): LER with its 95% CI and, for every decoder
                       but PyMatching, the LER ratio to PyMatching (and, for the NNs, to the
                       lookup table) with a paired 95% CI and paired z
  nn_float_models.csv  one row per model: size, setup, training time, ratio to PyMatching
                       at each p, and whether it meets the target
  nn_float.json        the run's settings, package versions, machine, git commit, choices
  nn_float_ler.png     LER vs. p, and LER relative to PyMatching
  nn_float_size.png    LER relative to PyMatching vs. parameter count, for every model
  models/<name>.pt     the models kept for Phase 3: the chosen model, the smallest that meets
                       the target, plus the two smallest other architectures that beat
                       PyMatching by at least 5% at every target p (a margin for the accuracy
                       quantization will cost), each in its better training setup

Target (docs/PLAN.md, Phase 2): match PyMatching within error bars across the target range.
A model meets it if, at each target p, it isn't significantly worse than PyMatching on the
same shots: paired z > -2. Exits nonzero if no model meets it.

    uv run scripts/nn_float_sweep.py                  # default model; ~10 min on a 10-core Mac
    uv run scripts/nn_float_sweep.py --noise uniform  # the uniform-noise comparison
"""

import argparse
import csv
import datetime
import json
import math
import multiprocessing as mp
import os
import platform
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pymatching  # noqa: E402
import stim  # noqa: E402
import torch  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

from qecdec.baselines import LookupTableDecoder, PyMatchingDecoder  # noqa: E402
from qecdec.data import EXPERIMENTS, fixed_shots  # noqa: E402
from qecdec.evaluate import Z_95, decode_shots, paired_z  # noqa: E402
from qecdec.models import NNDecoder, param_count  # noqa: E402
from qecdec.sim import DEFAULT_NOISE, NOISE_LABELS, NOISE_MODELS  # noqa: E402
from qecdec.train import TrainConfig, load_checkpoint, train_and_save  # noqa: E402

D = 3
Z_TARGET = -2.0  # paired z vs. PyMatching must stay above this at every target p
MARGIN = 0.95  # Phase 3 candidates: LER at most 0.95× PyMatching's at every target p
N_CANDIDATES = 2  # kept besides the chosen model
P_LABEL = {"uniform": "physical error rate p",
           "si1000": "SI1000 noise strength p (two-qubit gate error)"}  # by noise family

# Set from --noise by configure(): the experiment's p values and training setups.
NOISE = ""
TEST_PS: tuple[float, ...] = ()
TARGET_PS: tuple[float, ...] = ()
SETUPS: dict[str, tuple[float, ...]] = {}
SETUP_LABEL: dict[str, str] = {}


def pct(p: float) -> str:
    return f"{p * 100:g}%"


def configure(noise: str) -> None:
    global NOISE, TEST_PS, TARGET_PS, SETUPS, SETUP_LABEL
    exp = EXPERIMENTS[noise]
    NOISE, TEST_PS, TARGET_PS = noise, exp.test_ps, exp.target_ps
    SETUPS = {"single": (exp.train_p,), "mix": exp.mixture_ps}
    SETUP_LABEL = {"single": f"trained at p = {pct(exp.train_p)}",
                   "mix": f"trained on p = {exp.mixture[0] * 100:g}-{pct(exp.mixture[1])}"}


def target_range() -> str:
    return f"p = {TARGET_PS[0] * 100:g}-{pct(TARGET_PS[-1])}"

# Colors: categorical slots 1-2 of the reference data-viz palette mark the two highlighted
# models (the chosen and the best) in both plots; text inks for everything else.
HIGHLIGHT = {"chosen": "#257de0", "best": "#f47230"}
TEXT, TEXT_2, GRID, AXIS = "#191919", "#666666", "#e8e8e8", "#9a9a9a"
DEPTH_MARKER = {1: "o", 2: "s", 3: "^"}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--noise", choices=NOISE_MODELS, default=DEFAULT_NOISE)
    ap.add_argument("--widths", type=int, nargs="+", default=[16, 32, 64, 128])
    ap.add_argument("--depths", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--setups", nargs="+", choices=["single", "mix"], default=["single", "mix"])
    ap.add_argument("--samples", type=lambda s: int(float(s)), default=2**28,
                    help="training shots per model (default 2^28)")
    ap.add_argument("--batch", type=int, default=8192)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--retrain", action="store_true", help="ignore cached checkpoints")
    ap.add_argument("--lut-shots", type=lambda s: int(float(s)), default=10**8)
    ap.add_argument("--runs-dir", type=Path, help="default runs/nn_float/<noise>")
    ap.add_argument("--cache-dir", type=Path, default=Path(".cache/lut"))
    ap.add_argument("--out-dir", type=Path, help="default results/<noise>")
    args = ap.parse_args()
    args.runs_dir = args.runs_dir or Path("runs/nn_float") / args.noise
    args.out_dir = args.out_dir or Path("results") / args.noise
    return args


def git_state() -> dict:
    def git(*args):
        return subprocess.run(["git", *args], capture_output=True, text=True).stdout.strip()
    return {"commit": git("rev-parse", "HEAD") or None, "dirty": bool(git("status", "--porcelain"))}


def setup_of(cfg: TrainConfig) -> str:
    return next(name for name, ps in SETUPS.items() if tuple(ps) == tuple(cfg.train_ps))


def train_all(cfgs: list[TrainConfig], args: argparse.Namespace) -> tuple[dict[str, Path], int]:
    """Trains the configs without a cached checkpoint. Returns (paths, number trained)."""
    paths = {c.name: args.runs_dir / f"{c.name}-{c.key()}.pt" for c in cfgs}
    todo = [c for c in cfgs if args.retrain or not paths[c.name].exists()]
    print(f"{len(cfgs) - len(todo)} of {len(cfgs)} models already trained (cached in "
          f"{args.runs_dir}); training {len(todo)} on {min(args.workers, max(1, len(todo)))} "
          "processes", flush=True)
    todo.sort(key=lambda c: -param_count_of(c))  # biggest first packs the pool better
    start = time.time()
    if todo:
        with ProcessPoolExecutor(min(args.workers, len(todo)),
                                 mp_context=mp.get_context("spawn")) as pool:
            futures = {pool.submit(train_and_save, c.to_dict(), str(paths[c.name])): c
                       for c in todo}
            for done, future in enumerate(as_completed(futures), 1):
                future.result()
                print(f"  [{done}/{len(todo)}] {futures[future].name} "
                      f"({time.time() - start:.0f} s)", flush=True)
    return paths, len(todo)


def param_count_of(cfg: TrainConfig) -> int:
    n_in = (D * D - 1) * (cfg.rounds or cfg.d)
    w = cfg.width
    return (n_in + 1) * w + (cfg.depth - 1) * (w + 1) * w + w + 1


def paired_ratio(failed_ref: np.ndarray, failed_new: np.ndarray) -> tuple[float, float, float]:
    """LER ratio new/ref on the same shots, with a 95% CI.

    Delta method on log(ratio): with rare failures, Var ≈ (n_ref_only + n_new_only) /
    (f_new · f_ref), so failures both decoders share don't widen the interval.
    """
    f_ref, f_new = int(failed_ref.sum()), int(failed_new.sum())
    if f_ref == 0 or f_new == 0:
        return (math.nan,) * 3
    discordant = int(np.count_nonzero(failed_ref ^ failed_new))
    ratio = f_new / f_ref
    half = Z_95 * math.sqrt(discordant / (f_new * f_ref))
    return ratio, ratio * math.exp(-half), ratio * math.exp(half)


def evaluate_all(models: dict[str, NNDecoder], args: argparse.Namespace) -> tuple[list[dict], dict]:
    rows, lut_coverage = [], {}
    for p in TEST_PS:
        t = time.time()
        ts = fixed_shots(D, p, noise=NOISE)
        lut = LookupTableDecoder(ts.dem, train_shots=args.lut_shots, cache_dir=args.cache_dir)
        lut_coverage[p] = lut.coverage(ts.dets)
        decoders = {"pymatching": PyMatchingDecoder, "lookup_table": lut, **models}
        results, failed = decode_shots(decoders, ts.dem, ts.dets, ts.obs, d=D, rounds=D, p=p)
        for name, r in results.items():
            row = {"kind": "reference" if name in ("pymatching", "lookup_table") else "nn",
                   **r.row()}
            if name != "pymatching":
                ratio, lo, hi = paired_ratio(failed["pymatching"], failed[name])
                row.update(ratio_to_pymatching=ratio, ratio_lo=lo, ratio_hi=hi,
                           paired_z_vs_pymatching=paired_z(failed["pymatching"], failed[name]))
            if row["kind"] == "nn":
                ratio, lo, hi = paired_ratio(failed["lookup_table"], failed[name])
                row.update(ratio_to_lookup_table=ratio, ratio_to_lookup_table_lo=lo,
                           ratio_to_lookup_table_hi=hi,
                           paired_z_vs_lookup_table=paired_z(failed["lookup_table"], failed[name]))
            rows.append(row)
        pm = results["pymatching"]
        print(f"  p = {p:.2%}: {pm.shots:,} shots, PyMatching LER {pm.ler:.3e}, lookup table "
              f"{results['lookup_table'].ler / pm.ler:.3f}× ({time.time() - t:.0f} s)", flush=True)
    return rows, lut_coverage


def write_csv(rows: list[dict], path: Path) -> None:
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, restval="")
        writer.writeheader()
        writer.writerows(rows)


def geo_mean(xs) -> float:
    return float(np.exp(np.mean(np.log(xs))))


def summarize(cfgs, ckpts, rows) -> list[dict]:
    by = {(r["decoder"], r["p"]): r for r in rows}
    summary = []
    for c in cfgs:
        ratios = {p: by[c.name, p]["ratio_to_pymatching"] for p in TEST_PS}
        zs = {p: by[c.name, p]["paired_z_vs_pymatching"] for p in TEST_PS}
        ckpt = ckpts[c.name]
        summary.append({
            "model": c.name, "setup": setup_of(c), "width": c.width, "depth": c.depth,
            "params": param_count_of(c), "samples": c.samples,
            "train_seconds": round(ckpt["train_seconds"], 1),
            "final_loss": ckpt["history"][-1]["loss"],
            **{f"ratio_p{p * 100:g}": ratios[p] for p in TEST_PS},
            "target_ratio_geomean": geo_mean([ratios[p] for p in TARGET_PS]),
            "target_min_z": min(zs[p] for p in TARGET_PS),
            "meets_target": all(zs[p] > Z_TARGET for p in TARGET_PS),
            "has_margin": all(ratios[p] <= MARGIN for p in TARGET_PS),
            "ratio_to_lookup_table_geomean": geo_mean(
                [by[c.name, p]["ratio_to_lookup_table"] for p in TEST_PS]),
            "z_vs_lookup_table_min": min(by[c.name, p]["paired_z_vs_lookup_table"] for p in TEST_PS),
            "z_vs_lookup_table_max": max(by[c.name, p]["paired_z_vs_lookup_table"] for p in TEST_PS),
        })
    return summary


def style(ax) -> None:
    ax.grid(True, which="major", color=GRID, lw=0.8)
    ax.grid(True, which="minor", color=GRID, lw=0.4, alpha=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=TEXT_2, labelsize=8.5)


def p_axis(ax) -> None:
    ax.set_xscale("log")
    ax.set_xticks(TEST_PS)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x * 100:g}%"))
    ax.xaxis.set_minor_formatter(FuncFormatter(lambda x, _: ""))
    ax.set_xlabel(P_LABEL["si1000" if NOISE.startswith("si1000") else NOISE], color=TEXT)
    ax.axvspan(TARGET_PS[0] / 1.15, TARGET_PS[-1] * 1.15, color="#f4f4f4", zorder=0, lw=0)


def model_label(s: dict) -> str:
    return f"NN {s['width']}×{s['depth']}, {s['params']:,} params"


def spread(ys: list[float], gap: float) -> list[float]:
    """Nudge label heights apart so neighbors are at least `gap` apart, keeping the order."""
    order = np.argsort(ys)
    out = list(ys)
    for prev, cur in zip(order, order[1:]):
        out[cur] = max(out[cur], out[prev] + gap)
    return out


def plot_ler(rows, highlights: dict[str, str], summary: dict[str, dict], path: Path) -> None:
    """Left: LER vs. p. Right: LER ÷ PyMatching LER vs. p (paired, same shots).

    `highlights` maps model name -> role ("chosen" or "best"); one model can't be both.
    """
    def series(name, keys):
        return np.array([[r["p"], *(r[k] for k in keys)] for r in rows if r["decoder"] == name])

    def bars(ax, data, color, **kw):
        ax.errorbar(data[:, 0], data[:, 1], yerr=[data[:, 1] - data[:, 2], data[:, 3] - data[:, 1]],
                    color=color, lw=1.5, elinewidth=1, capsize=0, mec="white", mew=1, zorder=3,
                    **{"marker": "o", "ms": 5.5, **kw})

    lut_style = {"marker": "D", "ms": 4.5, "ls": (0, (4, 3))}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6), dpi=200)
    fig.patch.set_facecolor("white")

    ler = ("ler", "ler_lo", "ler_hi")
    bars(ax1, series("pymatching", ler), TEXT, label="PyMatching (target)")
    bars(ax1, series("lookup_table", ler), TEXT_2, label="lookup table (10^8 shots per p)",
         **lut_style)
    for name, role in highlights.items():
        bars(ax1, series(name, ler), HIGHLIGHT[role], label=f"{model_label(summary[name])} ({role})")
    p_axis(ax1)
    ax1.set_yscale("log")
    ax1.set_ylabel("logical error rate per shot", color=TEXT)
    ax1.set_title("Logical error rate", loc="left", fontsize=10.5, color=TEXT)
    leg = ax1.legend(loc="upper left", fontsize=8, frameon=False)
    for text in leg.get_texts():
        text.set_color(TEXT)
    style(ax1)

    ratio = ("ratio_to_pymatching", "ratio_lo", "ratio_hi")
    ax2.axhline(1.0, color=TEXT, lw=1.5, zorder=2)
    ax2.annotate("PyMatching", (0.01, 1.0), xycoords=("axes fraction", "data"), xytext=(0, 3),
                 textcoords="offset points", va="bottom", fontsize=8.5, color=TEXT)
    labeled = [("lookup_table", TEXT_2, "lookup table", lut_style)]
    labeled += [(name, HIGHLIGHT[role], f"{model_label(summary[name])}\n({role})", {})
                for name, role in highlights.items()]
    ends = []
    for name, color, label, kw in labeled:
        data = series(name, ratio)
        bars(ax2, data, color, **kw)
        ends.append((data[-1, 0], data[-1, 1], label))
    p_axis(ax2)
    ax2.margins(x=0.06)
    ax2.set_xlim(right=TEST_PS[-1] * 2.6)  # room for the end labels
    lo, hi = ax2.get_ylim()
    for (x, y, label), y_text in zip(ends, spread([e[1] for e in ends], 0.07 * (hi - lo))):
        ax2.annotate(label, (x, y), xytext=(x * 1.12, y_text), textcoords="data", va="center",
                     fontsize=8, color=TEXT)
    ax2.set_ylabel("LER ÷ PyMatching LER (same shots)", color=TEXT)
    ax2.set_title("Relative to PyMatching (below 1 = better)", loc="left", fontsize=10.5,
                  color=TEXT)
    style(ax2)
    fig.text(0.01, 0.01, f"Shaded: the target range, {target_range()}. Error bars: 95% intervals "
             "(Wilson for LER; paired, on the same shots, for ratios). The lookup table is built "
             "separately at each p from 10^8 shots.", fontsize=7.5, color=TEXT_2)
    fig.suptitle(f"Float MLP decoders vs. PyMatching: d = 3, 3 rounds, {NOISE_LABELS[NOISE]}",
                 x=0.01, ha="left", fontsize=11.5, color=TEXT)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def plot_size(summary: list[dict], lut_ratio: float, highlights: dict[str, str],
              candidates: list[str], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.8), dpi=200)
    fig.patch.set_facecolor("white")
    ax.axhline(1.0, color=TEXT, lw=1.5, zorder=2)
    ax.axhline(lut_ratio, color=TEXT_2, lw=1.2, ls=(0, (4, 3)), zorder=2)
    for s in summary:
        role = highlights.get(s["model"])
        color = HIGHLIGHT[role] if role else TEXT_2
        filled = s["setup"] == "single"
        ax.plot(s["params"], s["target_ratio_geomean"], ls="none",
                marker=DEPTH_MARKER.get(s["depth"], "o"), ms=8 if role else 7, color=color,
                mfc=color if filled else "white", mec=color, mew=1.2, zorder=4 if role else 3)
        if s["model"] in candidates and role != "chosen":
            ax.plot(s["params"], s["target_ratio_geomean"], ls="none", marker="o", ms=15,
                    mfc="none", mec=TEXT, mew=1, zorder=5)
        if role:
            right = role != "best"  # the best model is the largest, at the right edge
            ax.annotate(f"{role}: {s['width']}×{s['depth']}", (s["params"], s["target_ratio_geomean"]),
                        xytext=(9, -11) if right else (-9, -13), textcoords="offset points",
                        ha="left" if right else "right", fontsize=8.5, color=TEXT)
    ax.set_xscale("log")
    ax.set_xticks([500, 1000, 2000, 5000, 10000, 20000])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}"))
    ax.xaxis.set_minor_formatter(FuncFormatter(lambda x, _: ""))
    ax.set_xlabel("parameters (weights + biases)", color=TEXT)
    ax.set_ylabel(f"LER ÷ PyMatching LER\n(geometric mean over {target_range()})", color=TEXT)
    ax.set_title(f"Float MLP sweep, d = 3, {NOISE_LABELS[NOISE]}: accuracy vs. size", loc="left",
                 fontsize=10.5, color=TEXT, pad=10)
    handles = [Line2D([], [], ls="none", marker="o", ms=7, color=TEXT_2,
                      label="filled: " + SETUP_LABEL["single"]),
               Line2D([], [], ls="none", marker="o", ms=7, color=TEXT_2, mfc="white",
                      label="hollow: " + SETUP_LABEL["mix"])]
    handles += [Line2D([], [], ls="none", marker=m, ms=7, color=TEXT_2, mfc="white",
                       label=f"depth {d}") for d, m in DEPTH_MARKER.items()]
    handles += [Line2D([], [], color=TEXT, lw=1.5, label="PyMatching"),
                Line2D([], [], color=TEXT_2, lw=1.2, ls=(0, (4, 3)), label="lookup table"),
                Line2D([], [], ls="none", marker="o", ms=11, mfc="none", mec=TEXT, mew=1,
                       label="Phase 3 candidate")]
    leg = ax.legend(handles=handles, loc="upper right", fontsize=8, frameon=False, ncol=2)
    for text in leg.get_texts():
        text.set_color(TEXT)
    style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> int:
    args = parse_args()
    configure(args.noise)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    git = git_state()  # before writing any outputs, which would make the tree dirty
    start = time.time()
    cfgs = [TrainConfig(width=w, depth=dep, train_ps=SETUPS[s], noise=args.noise, d=D,
                        samples=args.samples, batch=args.batch, lr=args.lr, seed=args.seed)
            for s in args.setups for dep in args.depths for w in args.widths]

    paths, n_trained = train_all(cfgs, args)
    train_wall = time.time() - start
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    models, ckpts = {}, {}
    for c in cfgs:
        model, ckpts[c.name] = load_checkpoint(paths[c.name])
        assert param_count(model) == param_count_of(c)
        models[c.name] = NNDecoder(model)

    print("Scoring on the fixed test sets", flush=True)
    rows, lut_coverage = evaluate_all(models, args)
    summary = summarize(cfgs, ckpts, rows)

    passing = sorted((s for s in summary if s["meets_target"]),
                     key=lambda s: (s["params"], s["target_ratio_geomean"]))
    chosen = passing[0]["model"] if passing else None
    best = min(summary, key=lambda s: s["target_ratio_geomean"])["model"]
    # Phase 3 candidates: the chosen model, plus the smallest other architectures (width ×
    # depth) with margin, each in its better training setup (`passing` is sorted by size,
    # then by accuracy).
    candidates, archs = [], set()
    for s in passing:
        arch = (s["width"], s["depth"])
        if arch in archs or not (s["model"] == chosen or s["has_margin"]):
            continue
        if s["model"] == chosen or len(candidates) < 1 + N_CANDIDATES:
            candidates.append(s["model"])
            archs.add(arch)
    candidates.sort(key=lambda name: name != chosen)  # the chosen model first
    by_p = {(r["decoder"], r["p"]): r for r in rows}
    lut_ratio = geo_mean([by_p["lookup_table", p]["ratio_to_pymatching"] for p in TARGET_PS])

    write_csv(rows, args.out_dir / "nn_float.csv")
    write_csv(summary, args.out_dir / "nn_float_models.csv")
    highlights = {best: "best"}
    if chosen is not None and chosen != best:
        highlights = {chosen: "chosen", best: "best"}
    by_model = {s["model"]: s for s in summary}
    plot_ler(rows, highlights, by_model, args.out_dir / "nn_float_ler.png")
    model_dir = args.out_dir / "models"
    model_dir.mkdir(exist_ok=True)
    for old in model_dir.glob("nn_float_*.pt"):
        old.unlink()
    for name in candidates:
        shutil.copy(paths[name], model_dir / f"nn_float_{name}.pt")
    plot_size(summary, lut_ratio, highlights, candidates, args.out_dir / "nn_float_size.png")

    elapsed = time.time() - start
    record = {
        "script": "scripts/nn_float_sweep.py",
        "argv": sys.argv[1:],
        "settings": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "experiment": f"stim surface_code:rotated_memory_z, d = rounds = {D}",
        "noise": NOISE,
        "setups": {k: list(v) for k, v in SETUPS.items()},
        "test_sets": {"ps": list(TEST_PS), "shots": {str(p): int(by_p["pymatching", p]["shots"])
                                                      for p in TEST_PS},
                      "seeds": "qecdec.data.shot_seed('test', d, rounds, p, noise)"},
        "target": {"ps": list(TARGET_PS), "rule": f"paired z vs. PyMatching > {Z_TARGET} at "
                                                   "every target p"},
        "lookup_table": {"train_shots": args.lut_shots, "coverage": {str(p): c for p, c in
                                                                      lut_coverage.items()}},
        "chosen": chosen,
        "phase3_candidates": candidates,
        "phase3_rule": f"the chosen model, plus the {N_CANDIDATES} smallest other architectures "
                       f"with LER at most {MARGIN}x PyMatching's at every target p, each in its "
                       "better training setup",
        "best": best,
        "versions": {"python": platform.python_version(), "torch": str(torch.__version__),
                     "stim": stim.__version__, "pymatching": pymatching.__version__,
                     "numpy": np.__version__},
        "machine": {"platform": platform.platform(), "arch": platform.machine(),
                    "cpu_count": os.cpu_count()},
        "git": git,
        "finished": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "models_trained_this_run": n_trained,  # the rest came from cached checkpoints
        "train_wall_seconds": round(train_wall, 1),
        "wall_seconds": round(elapsed, 1),
    }
    (args.out_dir / "nn_float.json").write_text(json.dumps(record, indent=2) + "\n")

    print(f"\nDone in {elapsed / 60:.1f} min. Wrote nn_float.csv, nn_float_models.csv, "
          f"nn_float.json and the plots to {args.out_dir}/\n")
    print("LER ÷ PyMatching LER on the same shots (paired; below 1 is better). "
          f"Target: paired z > {Z_TARGET:g} at {target_range()}.\n'vs table': LER ÷ lookup-table "
          "LER, geometric mean over all p.")
    header = "".join(f"{p * 100:>7g}%" for p in TEST_PS)
    print(f"{'model':<30}{'params':>7}  {header}  {'min z':>6}  meets  {'vs table':>8}")
    print(f"{'lookup table':<30}{'':>7}  "
          + "".join(f"{by_p['lookup_table', p]['ratio_to_pymatching']:>8.3f}" for p in TEST_PS))
    for s in sorted(summary, key=lambda s: (s["setup"], s["params"])):
        cells = "".join(f"{s[f'ratio_p{p * 100:g}']:>8.3f}" for p in TEST_PS)
        marks = [label for label, hit in [("chosen", s["model"] == chosen),
                                          ("Phase 3 candidate", s["model"] in candidates[1:]),
                                          ("best", s["model"] == best)] if hit]
        mark = f" <- {', '.join(marks)}" if marks else ""
        print(f"{s['model']:<30}{s['params']:>7}  {cells}  {s['target_min_z']:>+6.1f}  "
              f"{'yes' if s['meets_target'] else 'no':<5}  "
              f"{s['ratio_to_lookup_table_geomean']:>8.3f}{mark}")
    if chosen is None:
        print("\nNo model meets the target.")
        return 1
    print(f"\nChosen (smallest that meets the target): {chosen}")
    print(f"Kept for Phase 3 in {model_dir}/: {', '.join(candidates)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
