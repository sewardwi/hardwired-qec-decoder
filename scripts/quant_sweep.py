"""Phase 3 deliverable: quantize and prune the Phase 2 models, and pick the hardware model.

--noise picks the noise model (default si1000-cz-var). The starting points ("parents") are
the float models Phase 2 kept for it (results/<noise>/nn_float.json, "phase3_candidates").
For each parent the sweep trains (`qecdec.quant`):

  grid         every weight width in W_BITS × activation width in A_BITS: QAT from the
               parent's weights, one power-of-two weight scale per unit, then iterative
               magnitude pruning to each sparsity in SPARSITY, fine-tuning after each step
               (one model per step)
  comparisons  one weight scale per layer instead of per unit (LAYERSCALE_BITS), and QAT
               from scratch instead of from the float weights (SCRATCH_BITS, with as many
               training shots as the parent's float training plus QAT), both unpruned

Runs train in parallel, one CPU thread each, and are cached in --runs-dir (default
runs/quant/<noise>/, not committed) under a hash of their settings.

Every model is turned into its integer golden model (`qecdec.golden`) and scored with it,
against PyMatching and against its float parent, on Phase 2's fixed test shots. The
Brevitas model must give the same decision on every distinct test input, or the sweep
stops. Cost: the golden model's bit operations (BOPs), Σ nonzero weights × weight bits ×
input bits (1 for the detection events, the activation width after). Phase 4 found BOPs
predict synthesized LUTs far better than the cost proxy Phase 3 first used (Σ nonzero
weights × weight bits, which ignores activation width): R² 0.99 vs. 0.92 on log LUTs.

Choices (same target as Phase 2: paired z vs. PyMatching > -2 at every target p). Every
model that meets the target or is lossless on the test shots is re-scored on fresh shots
(split "confirm"), and a choice must pass on both: the cheapest of many models that pass
once tends to be one that got lucky.
  chosen    the cheapest model that meets the target
  lossless  the cheapest model within error bars of its float parent (paired z vs. the
            parent > -2 at every target p)
  kept      chosen, lossless, and every model on the cost/accuracy Pareto front that meets
            the target (on the test shots)

Writes to --out-dir (default results/<noise>/quant/):
  quant.csv           one row per (decoder, p): LER with 95% CI, ratio and paired z vs.
                      PyMatching and vs. the float parent
  quant_models.csv    one row per model: widths, sparsity, BOPs, cost proxy, ratios, choices
  quant.json          the run's settings, versions, machine, git commit, choices
  quant_pareto.png    LER relative to PyMatching vs. BOPs, every model
  quant_ler.png       the chosen model vs. its float parent, PyMatching, the lookup table
  models/<name>.pt    the kept models' Brevitas checkpoints, with <name>.json, their golden
                      models (integer weights; scripts/golden_check.py exports the chosen one)

    uv run scripts/quant_sweep.py      # ~1 hour on a 10-core Mac; reruns only re-score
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
from qecdec.evaluate import Z_95, LerResult, decode_shots, paired_z  # noqa: E402
from qecdec.golden import pack_words, unpack_words  # noqa: E402
from qecdec.models import NNDecoder  # noqa: E402
from qecdec.quant import (  # noqa: E402
    QuantConfig,
    checkpoint_path,
    load_quant_checkpoint,
    train_quant_entry,
)
from qecdec.sim import DEFAULT_NOISE, NOISE_LABELS, NOISE_MODELS  # noqa: E402
from qecdec.train import load_checkpoint  # noqa: E402

D = 3
W_BITS = (2, 3, 4, 6, 8)
A_BITS = (3, 4, 6, 8)
SPARSITY = (0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9)
LAYERSCALE_BITS = ((4, 4), (6, 6))
SCRATCH_BITS = ((3, 4), (4, 4))
SCRATCH_SAMPLES = 2**28 + 2**26  # the parent's float training plus QAT
Z_TARGET = -2.0
COST = "bops"  # what "cheapest" means; see the docstring

# Colors: categorical slots 1-3 of the reference data-viz palette, one per parent (in the
# order Phase 2 lists them); text inks for everything else.
PARENT_COLORS = ("#257de0", "#f47230", "#00b894")
PARENT_MARKERS = ("o", "s", "^")
TEXT, TEXT_2, GRID, AXIS = "#191919", "#666666", "#e8e8e8", "#9a9a9a"
Y_MAX = 1.6  # the Pareto plot's y-axis stops here; models above are counted in a note

NOISE = ""
TEST_PS: tuple[float, ...] = ()
TARGET_PS: tuple[float, ...] = ()


def pct(p: float) -> str:
    return f"{p * 100:g}%"


def target_range() -> str:
    return f"p = {TARGET_PS[0] * 100:g}-{pct(TARGET_PS[-1])}"


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--noise", choices=NOISE_MODELS, default=DEFAULT_NOISE)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--lut-shots", type=lambda s: int(float(s)), default=10**8)
    ap.add_argument("--runs-dir", type=Path, help="default runs/quant/<noise>")
    ap.add_argument("--cache-dir", type=Path, default=Path(".cache/lut"))
    ap.add_argument("--out-dir", type=Path, help="default results/<noise>/quant")
    args = ap.parse_args()
    args.runs_dir = args.runs_dir or Path("runs/quant") / args.noise
    args.out_dir = args.out_dir or Path("results") / args.noise / "quant"
    return args


def git_state() -> dict:
    def git(*args):
        return subprocess.run(["git", *args], capture_output=True, text=True).stdout.strip()
    return {"commit": git("rev-parse", "HEAD") or None, "dirty": bool(git("status", "--porcelain"))}


def parents_of(noise: str) -> list[str]:
    record = json.loads((Path("results") / noise / "nn_float.json").read_text())
    paths = [Path("results") / noise / "models" / f"nn_float_{name}.pt"
             for name in record["phase3_candidates"]]
    for p in paths:
        if not p.exists():
            sys.exit(f"missing Phase 2 model {p}; run scripts/nn_float_sweep.py --noise {noise}")
    return [str(p) for p in paths]


def schedules(parents: list[str]) -> list[tuple[str, QuantConfig]]:
    """(group, config) for every training run; a grid run's config is its full schedule."""
    runs = []
    for parent in parents:
        runs += [("grid", QuantConfig(parent=parent, weight_bits=w, act_bits=a,
                                      sparsity=SPARSITY)) for w in W_BITS for a in A_BITS]
        runs += [("layerscale", QuantConfig(parent=parent, weight_bits=w, act_bits=a,
                                            per_channel=False)) for w, a in LAYERSCALE_BITS]
        runs += [("scratch", QuantConfig(parent=parent, weight_bits=w, act_bits=a,
                                         init="scratch", samples=SCRATCH_SAMPLES))
                 for w, a in SCRATCH_BITS]
    return runs


def run_cost(cfg: QuantConfig) -> float:
    """Rough training cost, for packing the pool (biggest first)."""
    width = int(cfg.parent_name.split("-w")[-1].split("x")[0])
    depth = int(cfg.parent_name.split("x")[1].split("-")[0])
    shots = cfg.samples + len(cfg.sparsity) * cfg.prune_samples
    return shots * width * depth


def train_all(runs: list[tuple[str, QuantConfig]], args) -> int:
    todo = [cfg for _, cfg in runs
            if not all(checkpoint_path(args.runs_dir, s).exists() for s in cfg.stages())]
    print(f"{len(runs) - len(todo)} of {len(runs)} training runs already done (cached in "
          f"{args.runs_dir}); training {len(todo)} on {min(args.workers, max(1, len(todo)))} "
          "processes", flush=True)
    todo.sort(key=lambda c: -run_cost(c))
    start = time.time()
    if todo:
        with ProcessPoolExecutor(min(args.workers, len(todo)),
                                 mp_context=mp.get_context("spawn")) as pool:
            futures = {pool.submit(train_quant_entry, c.to_dict(), str(args.runs_dir)): c
                       for c in todo}
            for done, future in enumerate(as_completed(futures), 1):
                future.result()
                print(f"  [{done}/{len(todo)}] {futures[future].name} "
                      f"({time.time() - start:.0f} s)", flush=True)
    return len(todo)


def paired_ratio(failed_ref, failed_new) -> tuple[float, float, float]:
    """LER ratio new/ref on the same shots with a 95% CI (delta method; see Phase 2)."""
    f_ref, f_new = int(failed_ref.sum()), int(failed_new.sum())
    if f_ref == 0 or f_new == 0:
        return (math.nan,) * 3
    discordant = int(np.count_nonzero(failed_ref ^ failed_new))
    ratio = f_new / f_ref
    half = Z_95 * math.sqrt(discordant / (f_new * f_ref))
    return ratio, ratio * math.exp(-half), ratio * math.exp(half)


def geo_mean(xs) -> float:
    return float(np.exp(np.mean(np.log(xs))))


def load_models(runs, args) -> tuple[dict, dict]:
    """{name: info} for every model (each grid run yields one per sparsity), and the parents."""
    models, parents = {}, {}
    for group, cfg in runs:
        for stage in cfg.stages():
            model, ckpt = load_quant_checkpoint(checkpoint_path(args.runs_dir, stage))
            try:
                golden, problem = model.to_golden(), ""
            except ValueError as err:  # e.g. a layer whose units all died
                golden, problem = None, str(err)
            models[stage.name] = {"group": group, "cfg": stage, "model": model, "ckpt": ckpt,
                                  "golden": golden, "problem": problem}
        if cfg.parent not in parents:
            parents[cfg.parent] = load_checkpoint(cfg.parent)[0]
    return models, parents


def check_brevitas_agrees(models: dict, words: np.ndarray) -> None:
    """The golden model must reproduce the Brevitas model on every distinct test input."""
    x = unpack_words(words, 24)
    xt = torch.from_numpy(x.astype(np.float32))
    for name, info in models.items():
        if info["golden"] is None:
            continue
        with torch.no_grad():
            brevitas = np.concatenate([info["model"](xt[i:i + 2**16]).double().numpy()
                                       for i in range(0, len(xt), 2**16)])
        if not np.array_equal(info["golden"].logits(x), brevitas):
            sys.exit(f"{name}: the golden model and the Brevitas model disagree")


def evaluate_all(models, parents, args, split="test", lut=True) -> tuple[list[dict], set]:
    rows, all_words = [], set()
    parent_label = {path: f"float:{Path(path).stem.removeprefix('nn_float_')}" for path in parents}
    for p in TEST_PS:
        t = time.time()
        ts = fixed_shots(D, p, noise=NOISE, split=split)
        decoders = {"pymatching": PyMatchingDecoder}
        if lut:
            decoders["lookup_table"] = LookupTableDecoder(ts.dem, train_shots=args.lut_shots,
                                                          cache_dir=args.cache_dir)
        decoders.update({parent_label[path]: NNDecoder(model) for path, model in parents.items()})
        results, failed = decode_shots(decoders, ts.dem, ts.dets, ts.obs, d=D, rounds=D, p=p)
        # The quantized models: run each once per distinct input, shared across models.
        words, inverse = np.unique(pack_words(ts.dets), return_inverse=True)
        inverse = inverse.reshape(-1)
        x = unpack_words(words, ts.dets.shape[1])
        all_words.update(words.tolist())
        for name, info in models.items():
            t0 = time.perf_counter()
            if info["golden"] is not None:
                flip = info["golden"].forward(x) > 0
            else:
                flip = NNDecoder(info["model"]).decode_batch(x.astype(bool))
            failed[name] = flip[inverse] != ts.obs
            results[name] = LerResult(name, D, D, p, len(ts.obs), int(failed[name].sum()),
                                      time.perf_counter() - t0)
        for name, r in results.items():
            kind = ("reference" if name in ("pymatching", "lookup_table")
                    else "float" if name.startswith("float:") else "quant")
            row = {"kind": kind, "split": split, **r.row()}
            if name != "pymatching":
                ratio, lo, hi = paired_ratio(failed["pymatching"], failed[name])
                row.update(ratio_to_pymatching=ratio, ratio_lo=lo, ratio_hi=hi,
                           paired_z_vs_pymatching=paired_z(failed["pymatching"], failed[name]))
            if kind == "quant":
                parent = parent_label[models[name]["cfg"].parent]
                ratio, lo, hi = paired_ratio(failed[parent], failed[name])
                row.update(parent=parent, ratio_to_parent=ratio, ratio_to_parent_lo=lo,
                           ratio_to_parent_hi=hi,
                           paired_z_vs_parent=paired_z(failed[parent], failed[name]))
            rows.append(row)
        pm = results["pymatching"]
        print(f"  {split} p = {pct(p)}: {pm.shots:,} shots, PyMatching LER {pm.ler:.3e} "
              f"({time.time() - t:.0f} s)", flush=True)
    return rows, all_words


def summarize(models, rows) -> list[dict]:
    by = {(r["decoder"], r["p"]): r for r in rows}
    summary = []
    for name, info in models.items():
        cfg, golden = info["cfg"], info["golden"]
        ratios = {p: by[name, p]["ratio_to_pymatching"] for p in TEST_PS}
        zs = {p: by[name, p]["paired_z_vs_pymatching"] for p in TEST_PS}
        zs_parent = {p: by[name, p]["paired_z_vs_parent"] for p in TEST_PS}
        cost = golden.cost() if golden else {}
        summary.append({
            "model": name, "group": info["group"], "parent": cfg.parent_name,
            "weight_bits": cfg.weight_bits, "act_bits": cfg.act_bits,
            "scales": "per unit" if cfg.per_channel else "per layer", "init": cfg.init,
            "sparsity": cfg.final_sparsity,
            "cost_proxy": cost.get("cost_proxy", math.nan),
            "nonzero_weights": cost.get("nonzero_weights", math.nan),
            "bops": cost.get("bops", math.nan),
            "acc_bits": "/".join(map(str, cost.get("acc_bits", []))),
            "train_seconds": round(info["ckpt"]["train_seconds"], 1),
            "final_loss": info["ckpt"]["history"][-1]["loss"],
            **{f"ratio_p{p * 100:g}": ratios[p] for p in TEST_PS},
            "target_ratio_geomean": geo_mean([ratios[p] for p in TARGET_PS]),
            "target_min_z": min(zs[p] for p in TARGET_PS),
            "meets_target": bool(golden) and all(zs[p] > Z_TARGET for p in TARGET_PS),
            "ratio_to_parent_geomean": geo_mean(
                [by[name, p]["ratio_to_parent"] for p in TARGET_PS]),
            "target_min_z_vs_parent": min(zs_parent[p] for p in TARGET_PS),
            "lossless": bool(golden) and all(zs_parent[p] > Z_TARGET for p in TARGET_PS),
            "problem": info["problem"],
        })
    return summary


def pareto_front(summary: list[dict]) -> list[str]:
    """Models no other model beats on both cost (BOPs) and accuracy (target geomean ratio)."""
    valid = sorted((s for s in summary if not math.isnan(s[COST])),
                   key=lambda s: (s[COST], s["target_ratio_geomean"]))
    front, best = [], math.inf
    for s in valid:
        if s["target_ratio_geomean"] < best:
            front.append(s["model"])
            best = s["target_ratio_geomean"]
    return front


def write_csv(rows: list[dict], path: Path) -> None:
    """Floats to 7 significant figures, which keeps the files small."""
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, restval="")
        writer.writeheader()
        writer.writerows({k: f"{v:.7g}" if isinstance(v, float) else v for k, v in row.items()}
                         for row in rows)


def style(ax) -> None:
    ax.grid(True, which="major", color=GRID, lw=0.8)
    ax.grid(True, which="minor", color=GRID, lw=0.4, alpha=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=TEXT_2, labelsize=8.5)


def short(parent_name: str) -> str:
    """"d3-si1000-cz-var-w32x3-p0.3" -> "32×3"."""
    w, d = parent_name.split("-w")[-1].split("-")[0].split("x")
    return f"{w}×{d}"


def plot_pareto(summary, front, chosen, lossless, parent_order, parent_ratio, path) -> None:
    fig, ax = plt.subplots(figsize=(10.8, 5.4), dpi=200)
    fig.patch.set_facecolor("white")
    ax.axhline(1.0, color=TEXT, lw=1.5, zorder=2)
    ax.annotate("PyMatching", (0.005, 1.0), xycoords=("axes fraction", "data"), xytext=(0, 3),
                textcoords="offset points", va="bottom", fontsize=8.5, color=TEXT)
    colors = dict(zip(parent_order, PARENT_COLORS))
    markers = dict(zip(parent_order, PARENT_MARKERS))
    valid = [s for s in summary if not math.isnan(s[COST])]
    off_chart = sum(s["target_ratio_geomean"] > Y_MAX for s in valid)
    for s in valid:
        y = s["target_ratio_geomean"]
        if y > Y_MAX:
            continue
        color = colors[s["parent"]]
        if s["group"] == "grid":
            filled = s["sparsity"] == 0
            ax.plot(s[COST], y, ls="none", marker=markers[s["parent"]], ms=5.5,
                    color=color, mfc=color if filled else "white", mec=color, mew=1,
                    alpha=0.9, zorder=3)
        else:
            ax.plot(s[COST], y, ls="none", marker="x" if s["group"] == "layerscale"
                    else "+", ms=6.5, color=color, mew=1.3, zorder=3)
    by = {s["model"]: s for s in summary}
    fx = [by[m][COST] for m in front if by[m]["target_ratio_geomean"] <= Y_MAX]
    fy = [by[m]["target_ratio_geomean"] for m in front if by[m]["target_ratio_geomean"] <= Y_MAX]
    ax.step(fx, fy, where="post", color=TEXT, lw=1.2, zorder=4)
    for parent in parent_order:
        ax.axhline(parent_ratio[parent], color=colors[parent], lw=1.2, ls=(0, (4, 3)), zorder=2)
    ax.set_xscale("log")
    ticks = [t for t in (250, 500, 1000, 2000, 5000, 10000, 20000, 50000, 100000, 200000)
             if min(fx) / 2 <= t <= max(s[COST] for s in valid) * 1.5]
    ax.set_xticks(ticks)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}"))
    ax.xaxis.set_minor_formatter(FuncFormatter(lambda x, _: ""))
    # The good models crowd together near 1×, so their labels go in the empty upper right
    # (expensive and inaccurate: nothing is there), with leader lines.
    for name, role, y_text in [(chosen, "chosen", 0.62), (lossless, "lossless", 0.44)]:
        if name is None:
            continue
        s = by[name]
        ax.plot(s[COST], s["target_ratio_geomean"], ls="none", marker="o", ms=15,
                mfc="none", mec=TEXT, mew=1.2, zorder=5)
        label = (f"{role}: {short(s['parent'])}, w{s['weight_bits']}a{s['act_bits']}"
                 + (f", {s['sparsity']:.0%} pruned" if s["sparsity"] else "")
                 + f"\n{s[COST]:,.0f} BOPs, {s['target_ratio_geomean']:.3f}× PyMatching")
        ax.annotate(label, (s[COST], s["target_ratio_geomean"]), xytext=(0.72, y_text),
                    textcoords="axes fraction", fontsize=8, color=TEXT, ha="left", va="center",
                    bbox={"fc": "white", "ec": "none", "alpha": 0.85, "pad": 1.5}, zorder=6,
                    arrowprops={"arrowstyle": "-", "color": TEXT_2, "lw": 0.8, "shrinkA": 2,
                                "shrinkB": 8})
    ax.set_xlabel("bit operations (BOPs): nonzero weights × weight bits × input bits",
                  color=TEXT)
    ax.set_ylabel(f"LER ÷ PyMatching LER\n(geometric mean over {target_range()})", color=TEXT)
    ax.set_ylim(top=Y_MAX)
    ax.set_title(f"Quantized and pruned decoders, d = 3, {NOISE_LABELS[NOISE]}: accuracy vs. "
                 "size", loc="left", fontsize=10.5, color=TEXT, pad=10)
    handles = [Line2D([], [], ls="none", marker=markers[p], ms=6, color=colors[p],
                      label=f"from float {short(p)}") for p in parent_order]
    handles += [Line2D([], [], ls="none", marker="o", ms=6, color=TEXT_2, label="filled: unpruned"),
                Line2D([], [], ls="none", marker="o", ms=6, color=TEXT_2, mfc="white",
                       label=f"hollow: pruned {SPARSITY[0]:.0%}-{SPARSITY[-1]:.0%}"),
                Line2D([], [], ls="none", marker="x", ms=6, color=TEXT_2, mew=1.3,
                       label="one weight scale per layer"),
                Line2D([], [], ls="none", marker="+", ms=7, color=TEXT_2, mew=1.3,
                       label="QAT from scratch"),
                Line2D([], [], color=TEXT, lw=1.2, label="Pareto front"),
                Line2D([], [], color=TEXT_2, lw=1.2, ls=(0, (4, 3)),
                       label="float parent (its color)")]
    leg = ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8,
                    frameon=False)
    for text in leg.get_texts():
        text.set_color(TEXT)
    style(ax)
    note = (f"Grid: weights {', '.join(map(str, W_BITS))} bits × activations "
            f"{', '.join(map(str, A_BITS))} bits, one power-of-two scale per unit, each pruned "
            "in steps. ")
    if off_chart:
        note += f"{off_chart} models above {Y_MAX}× PyMatching aren't shown."
    fig.text(0.01, 0.01, note, fontsize=7, color=TEXT_2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def plot_ler(rows, chosen_info, chosen_summary, parent_color, path) -> None:
    """Left: LER vs. p. Right: relative to PyMatching. Chosen model vs. its float parent."""
    parent = f"float:{chosen_info['cfg'].parent_name}"
    name = chosen_info["cfg"].name

    def series(dec, keys):
        return np.array([[r["p"], *(r[k] for k in keys)] for r in rows
                         if r["decoder"] == dec and r["split"] == "test"])

    def bars(ax, data, color, **kw):
        ax.errorbar(data[:, 0], data[:, 1], yerr=[data[:, 1] - data[:, 2], data[:, 3] - data[:, 1]],
                    color=color, lw=1.5, elinewidth=1, capsize=0, mew=1, zorder=3,
                    **{"marker": "o", "ms": 5.5, "mec": "white", **kw})

    s = chosen_summary
    label_q = (f"quantized {short(s['parent'])}, w{s['weight_bits']}a{s['act_bits']}"
               + (f", {s['sparsity']:.0%} pruned" if s["sparsity"] else "") + " (chosen)")
    label_f = f"float {short(s['parent'])} (its parent)"
    lut_style = {"marker": "D", "ms": 4.5, "ls": (0, (4, 3))}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6), dpi=200)
    fig.patch.set_facecolor("white")
    ler = ("ler", "ler_lo", "ler_hi")
    bars(ax1, series("pymatching", ler), TEXT, label="PyMatching (target)")
    bars(ax1, series("lookup_table", ler), TEXT_2, label="lookup table (10^8 shots per p)",
         **lut_style)
    color = parent_color  # the parent's color in the Pareto plot, for both of its models
    parent_style = {"marker": "s", "ms": 5, "mfc": "white", "mec": color, "ls": (0, (4, 3))}
    bars(ax1, series(parent, ler), color, label=label_f, **parent_style)
    bars(ax1, series(name, ler), color, label=label_q)
    ratio = ("ratio_to_pymatching", "ratio_lo", "ratio_hi")
    ax2.axhline(1.0, color=TEXT, lw=1.5, zorder=2)
    ax2.annotate("PyMatching", (0.01, 1.0), xycoords=("axes fraction", "data"), xytext=(0, 3),
                 textcoords="offset points", va="bottom", fontsize=8.5, color=TEXT)
    bars(ax2, series("lookup_table", ratio), TEXT_2, **lut_style)
    bars(ax2, series(parent, ratio), color, **parent_style)
    bars(ax2, series(name, ratio), color)
    for ax in (ax1, ax2):
        ax.set_xscale("log")
        ax.set_xticks(TEST_PS)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x * 100:g}%"))
        ax.xaxis.set_minor_formatter(FuncFormatter(lambda x, _: ""))
        ax.set_xlabel("SI1000 noise strength p (two-qubit gate error)"
                      if NOISE.startswith("si1000") else "physical error rate p", color=TEXT)
        ax.axvspan(TARGET_PS[0] / 1.15, TARGET_PS[-1] * 1.15, color="#f4f4f4", zorder=0, lw=0)
        style(ax)
    ax1.set_yscale("log")
    ax1.set_ylabel("logical error rate per shot", color=TEXT)
    ax1.set_title("Logical error rate", loc="left", fontsize=10.5, color=TEXT)
    leg = ax1.legend(loc="upper left", fontsize=8, frameon=False)
    for text in leg.get_texts():
        text.set_color(TEXT)
    ax2.set_ylabel("LER ÷ PyMatching LER (same shots)", color=TEXT)
    ax2.set_title("Relative to PyMatching (below 1 = better)", loc="left", fontsize=10.5,
                  color=TEXT)
    fig.text(0.01, 0.01, f"Shaded: the target range, {target_range()}. Error bars: 95% intervals "
             "(Wilson for LER; paired, on the same shots, for ratios). The quantized model is "
             "scored with its integer golden model.", fontsize=7.5, color=TEXT_2)
    fig.suptitle(f"Chosen quantized decoder vs. PyMatching: d = 3, 3 rounds, {NOISE_LABELS[NOISE]}",
                 x=0.01, ha="left", fontsize=11.5, color=TEXT)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def main() -> int:
    global NOISE, TEST_PS, TARGET_PS
    args = parse_args()
    NOISE = args.noise
    exp = EXPERIMENTS[NOISE]
    TEST_PS, TARGET_PS = exp.test_ps, exp.target_ps
    args.out_dir.mkdir(parents=True, exist_ok=True)
    git = git_state()  # before writing any outputs, which would make the tree dirty
    start = time.time()

    parent_paths = parents_of(NOISE)
    runs = schedules(parent_paths)
    n_trained = train_all(runs, args)
    train_wall = time.time() - start

    torch.set_num_threads(min(8, os.cpu_count() or 1))
    models, parents = load_models(runs, args)
    print(f"Scoring {len(models)} quantized models, {len(parents)} float parents, PyMatching and "
          "the lookup table on the fixed test sets", flush=True)
    rows, words = evaluate_all(models, parents, args)
    check_brevitas_agrees(models, np.array(sorted(words), dtype=np.int64))
    print(f"  the golden and Brevitas models agree on all {len(words):,} distinct test inputs",
          flush=True)
    summary = summarize(models, rows)

    parent_order = [Path(p).stem.removeprefix("nn_float_") for p in parent_paths]
    by_p = {(r["decoder"], r["p"]): r for r in rows}
    parent_ratio = {name: geo_mean([by_p[f"float:{name}", p]["ratio_to_pymatching"]
                                    for p in TARGET_PS]) for name in parent_order}
    front = pareto_front(summary)

    def cheapest(rule):
        ok = [s for s in summary if rule(s)]
        return min(ok, key=lambda s: (s[COST], s["target_ratio_geomean"]))["model"] \
            if ok else None

    # Fresh shots for every model that meets the target (or is lossless) on the test shots.
    # Picking the cheapest of many models that pass favors one that got lucky on those shots,
    # so a choice must also pass on shots it wasn't picked on.
    by_model = {s["model"]: s for s in summary}
    candidates = [s["model"] for s in summary if s["meets_target"] or s["lossless"]]
    print(f"Re-scoring the {len(candidates)} models that meet the target or are lossless on "
          "fresh shots", flush=True)
    confirm_rows, _ = evaluate_all({m: models[m] for m in candidates}, parents, args,
                                   split="confirm", lut=False)
    by_c = {(r["decoder"], r["p"]): r for r in confirm_rows}
    for m in candidates:
        s = by_model[m]
        s["confirm_ratio_geomean"] = geo_mean([by_c[m, p]["ratio_to_pymatching"] for p in TARGET_PS])
        s["confirm_min_z"] = min(by_c[m, p]["paired_z_vs_pymatching"] for p in TARGET_PS)
        s["confirm_min_z_vs_parent"] = min(by_c[m, p]["paired_z_vs_parent"] for p in TARGET_PS)
        s["confirm_meets_target"] = s["confirm_min_z"] > Z_TARGET
        s["confirm_lossless"] = s["confirm_min_z_vs_parent"] > Z_TARGET

    chosen = cheapest(lambda s: s["meets_target"] and s.get("confirm_meets_target", False))
    lossless = cheapest(lambda s: s["lossless"] and s.get("confirm_lossless", False))
    # The cheaper models that passed on the test shots but not on the fresh ones.
    passed_once = {role: sorted((m for m in candidates
                                 if by_model[m][test_key] and not by_model[m][confirm_key]
                                 and (pick is None or by_model[m][COST] < by_model[pick][COST])),
                                key=lambda m: by_model[m][COST])
                   for role, pick, test_key, confirm_key in
                   [("chosen", chosen, "meets_target", "confirm_meets_target"),
                    ("lossless", lossless, "lossless", "confirm_lossless")]}
    kept = [m for m in dict.fromkeys([chosen, lossless, *front])
            if m is not None and (m in (chosen, lossless) or by_model[m]["meets_target"])]
    for s in summary:
        s.update(pareto=s["model"] in front, chosen=s["model"] == chosen,
                 lossless_choice=s["model"] == lossless, kept=s["model"] in kept)

    write_csv(rows + confirm_rows, args.out_dir / "quant.csv")
    write_csv(sorted(summary, key=lambda s: (s["parent"], s["group"], s["weight_bits"],
                                             s["act_bits"], s["sparsity"])),
              args.out_dir / "quant_models.csv")
    plot_pareto(summary, front, chosen, lossless, parent_order, parent_ratio,
                args.out_dir / "quant_pareto.png")
    if chosen:
        color = dict(zip(parent_order, PARENT_COLORS))[by_model[chosen]["parent"]]
        plot_ler(rows, models[chosen], by_model[chosen], color, args.out_dir / "quant_ler.png")
    model_dir = args.out_dir / "models"
    model_dir.mkdir(exist_ok=True)
    for old in list(model_dir.glob("*.pt")) + list(model_dir.glob("*.json")):
        old.unlink()
    for m in kept:
        info = models[m]
        shutil.copy(checkpoint_path(args.runs_dir, info["cfg"]), model_dir / f"{m}.pt")
        info["golden"].save(model_dir / f"{m}.json", model=m, config=info["cfg"].to_dict(),
                            noise=NOISE)

    elapsed = time.time() - start
    record = {
        "script": "scripts/quant_sweep.py",
        "argv": sys.argv[1:],
        "settings": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "noise": NOISE,
        "parents": parent_paths,
        "grid": {"weight_bits": W_BITS, "act_bits": A_BITS, "sparsity": SPARSITY,
                 "qat_samples": QuantConfig.samples, "prune_samples": QuantConfig.prune_samples,
                 "lr": QuantConfig.lr, "batch": QuantConfig.batch},
        "comparisons": {"per_layer_scales": LAYERSCALE_BITS, "scratch": SCRATCH_BITS,
                        "scratch_samples": SCRATCH_SAMPLES},
        "target": {"ps": list(TARGET_PS), "rule": f"paired z vs. PyMatching > {Z_TARGET} at "
                                                   "every target p"},
        "choice_rule": "cheapest by BOPs that passes on both the test and the fresh "
                       "'confirm' shots; lossless: paired z vs. the float parent > "
                       f"{Z_TARGET} at every target p",
        "cost": "bops: sum over layers of nonzero integer weights x weight bits x input bits",
        "cost_proxy": "sum over layers of nonzero integer weights x weight bits (Phase 3's "
                      "first choice of cost; kept as a column)",
        "distinct_test_inputs_checked": len(words),
        "chosen": chosen,
        "lossless": lossless,
        "passed_test_only": passed_once,
        "confirmed_candidates": len(candidates),
        "pareto_front": front,
        "kept": kept,
        "versions": {"python": platform.python_version(), "torch": str(torch.__version__),
                     "stim": stim.__version__, "pymatching": pymatching.__version__,
                     "numpy": np.__version__},
        "machine": {"platform": platform.platform(), "arch": platform.machine(),
                    "cpu_count": os.cpu_count()},
        "git": git,
        "finished": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "runs_trained_this_run": n_trained,
        "train_wall_seconds": round(train_wall, 1),
        "wall_seconds": round(elapsed, 1),
    }
    (args.out_dir / "quant.json").write_text(json.dumps(record, indent=2) + "\n")

    print(f"\nDone in {elapsed / 60:.1f} min. Wrote results to {args.out_dir}/\n")
    print(f"Float parents, LER ÷ PyMatching (geometric mean over {target_range()}): "
          + ", ".join(f"{short(n)} {r:.3f}" for n, r in parent_ratio.items()))
    print(f"\nPareto front (BOPs vs. accuracy); target: paired z > {Z_TARGET:g} at every "
          "target p")
    print(f"{'model':<52}{'BOPs':>8}{'ratio':>8}{'min z':>7}  meets  {'vs parent':>9}")
    for m in front:
        s = by_model[m]
        marks = [label for label, hit in [("chosen", m == chosen), ("lossless", m == lossless)]
                 if hit]
        print(f"{m:<52}{s[COST]:>8,.0f}{s['target_ratio_geomean']:>8.3f}"
              f"{s['target_min_z']:>+7.1f}  {'yes' if s['meets_target'] else 'no':<5}  "
              f"{s['ratio_to_parent_geomean']:>9.3f}" + (f" <- {', '.join(marks)}" if marks else ""))
    for role, skipped in passed_once.items():
        for m in skipped:
            s = by_model[m]
            print(f"Passed on the test shots but not on fresh ones, so not {role}: {m} ("
                  f"{s[COST]:,.0f} BOPs, fresh min z {s['confirm_min_z']:+.1f}, vs. parent "
                  f"{s['confirm_min_z_vs_parent']:+.1f})")
    for role, m in (("Chosen", chosen), ("Lossless", lossless)):
        if m and m not in front:
            s = by_model[m]
            print(f"{role} (not on the front): {m}, {s[COST]:,.0f} BOPs, "
                  f"{s['target_ratio_geomean']:.3f}× PyMatching")
    if chosen is None:
        print("\nNo quantized model meets the target.")
        return 1
    s = by_model[chosen]
    print(f"\nChosen: {chosen}\n  {s[COST]:,.0f} BOPs (cost proxy {s['cost_proxy']:,.0f}), "
          f"{s['nonzero_weights']} nonzero "
          f"weights, accumulators {s['acc_bits']} bits\n  test: {s['target_ratio_geomean']:.3f}× "
          f"PyMatching, {s['ratio_to_parent_geomean']:.3f}× its float parent (min z vs. parent "
          f"{s['target_min_z_vs_parent']:+.1f})\n  fresh shots: {s['confirm_ratio_geomean']:.3f}× "
          f"PyMatching (min z {s['confirm_min_z']:+.1f})")
    print(f"Kept {len(kept)} models in {model_dir}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
