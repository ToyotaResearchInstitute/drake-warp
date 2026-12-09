"""Plot the runs that `benchmarks/run.py` saved.

Run with:
    uv run benchmarks/plot.py [RUN.json ...] [--last N] [--output plot.png]

With no files, plots the latest `--last` runs (default 1) in
`benchmarks/results/`. For each example, it plots against the number of
worlds:

- real-time rate, per step: time step h over the step's wall time. A frame's
  step wall time is its physics time divided by its substeps. Markers are
  medians over the timed frames; error bars span the 5th to 95th percentiles.
- wall time: total physics time of the timed frames [s].
- throughput: worlds × steps / wall time [world-steps/s].

The same numbers are printed as a table.
"""

import argparse
import json
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parent / "results"

# Categorical colors in fixed order, one per run, each with its own marker.
COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600")
COLORS += ("#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
MARKERS = ("o", "s", "^", "D", "v", "P", "X", "*")

# Axis label and key of each row, top to bottom.
ROWS = (
    ("real-time rate\n(dt / step wall time)", "realtime"),
    ("wall time [s]\n(total physics time)", "wall"),
    ("throughput [world-steps/s]\n(worlds × steps / wall)", "throughput"),
)
PERCENTILES = (5.0, 50.0, 95.0)


def _label(run):
    dirty = "+" if run["dirty"] else ""
    device = {r["device"] for r in run["results"]}
    return (
        f"{run['commit'][:8]}{dirty} {run['subject'][:40]}"
        f" ({run['date'][:16]}, {', '.join(sorted(device))})"
    )


def _series(run):
    """Map example -> {worlds: {"realtime": per-frame samples, "wall",
    "throughput": totals}}."""
    out = {}
    for r in run["results"]:
        n = r["world_count"]
        frame = np.asarray(r["physics_seconds"])  # [s] per timed frame
        substeps = r["steps"] / r["frames"]
        h = r["sim_seconds"] / r["steps"]  # time step [s]
        wall = frame.sum()
        out.setdefault(r["example"], {})[n] = {
            "realtime": h * substeps / frame,
            "wall": wall,
            "throughput": n * r["steps"] / wall,
        }
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("runs", nargs="*", type=Path)
    parser.add_argument("--last", type=int, default=1)
    parser.add_argument("--output", type=Path, help="save instead of showing")
    opts = parser.parse_args()

    paths = opts.runs or sorted(RESULTS.glob("*.json"))[-opts.last :]
    if not paths:
        raise SystemExit(f"no runs in {RESULTS}; run benchmarks/run.py")
    if len(paths) > len(COLORS):
        raise SystemExit(f"at most {len(COLORS)} runs")
    runs = [json.loads(p.read_text()) for p in paths]
    series = [_series(run) for run in runs]
    examples = sorted({e for s in series for e in s})

    for i, run in enumerate(runs):
        print(f"[{i}] {_label(run)}")
    for example in examples:
        print(f"\n{example}")
        print(
            f"  run {'worlds':>6}  {'real-time rate [5%, 95%]':>26}"
            f"  {'wall [s]':>9}  {'world-steps/s':>13}"
        )
        for i, s in enumerate(series):
            for n, q in sorted(s.get(example, {}).items()):
                lo, mid, hi = np.percentile(q["realtime"], PERCENTILES)
                rate = f"{mid:.3g} [{lo:.3g}, {hi:.3g}]"
                print(
                    f"  [{i}] {n:>6}  {rate:>26}  {q['wall']:>9.3f}"
                    f"  {q['throughput']:>13.0f}"
                )

    import matplotlib

    if opts.output:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import LogFormatter

    class PlainLogFormatter(LogFormatter):
        """Label the ticks `LogFormatter` would, as plain numbers.

        Minor ticks are labeled only on axes spanning less than a decade.
        """

        def __call__(self, x, pos=None):
            return f"{x:g}" if super().__call__(x, pos) else ""

    fig, axes = plt.subplots(
        len(ROWS),
        len(examples),
        figsize=(3.2 * len(examples), 2.8 * len(ROWS) + 0.4 * len(runs)),
        squeeze=False,
        constrained_layout=True,
    )
    for c, example in enumerate(examples):
        for i, (run, s) in enumerate(zip(runs, series, strict=True)):
            if example not in s:
                continue
            worlds = sorted(s[example])
            # Spread the runs slightly along x so their bars do not overlap.
            x = np.array(worlds) * 2.0 ** (0.06 * (i - (len(runs) - 1) / 2))
            style = {
                "color": COLORS[i],
                "marker": MARKERS[i],
                "markersize": 6,
                "linewidth": 2,
                "label": _label(run),
            }
            q = [s[example][n] for n in worlds]
            lo, mid, hi = np.array(
                [np.percentile(p["realtime"], PERCENTILES) for p in q]
            ).T
            axes[0, c].errorbar(
                x,
                mid,
                yerr=(mid - lo, hi - mid),
                elinewidth=1.5,
                capsize=3,
                **style,
            )
            for row in (1, 2):
                key = ROWS[row][1]
                axes[row, c].plot(x, [p[key] for p in q], **style)
        axes[0, c].set_title(example, fontsize=11)
        axes[-1, c].set_xlabel("worlds")
    for row, (name, _) in enumerate(ROWS):
        axes[row, 0].set_ylabel(name)
    for ax in axes.flat:
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.xaxis.set_major_formatter("{x:g}")
        ax.yaxis.set_major_formatter(
            PlainLogFormatter(minor_thresholds=(1, 0.4))
        )
        ax.yaxis.set_minor_formatter(
            PlainLogFormatter(minor_thresholds=(1, 0.4))
        )
        ax.grid(True, which="both", color="#e6e6e6", linewidth=0.6)
        ax.tick_params(labelsize=8, which="both")
        ax.spines[["top", "right"]].set_visible(False)
    # One entry per run, in run order, from whichever panel drew it.
    entries = {}
    for ax in axes.flat:
        for handle, label in zip(*ax.get_legend_handles_labels(), strict=True):
            entries.setdefault(label, handle)
    labels = [_label(run) for run in runs]
    handles = [entries[label] for label in labels]
    fig.legend(
        handles,
        labels,
        loc="outside lower center",
        frameon=False,
    )
    if opts.output:
        fig.savefig(opts.output, dpi=150)
        print(f"\nwrote {opts.output}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
