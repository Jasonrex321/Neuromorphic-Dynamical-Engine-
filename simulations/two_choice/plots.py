"""Draw the figures for the two-choice model from the saved runs.

Run `run_all.py` first, then (from the repository root or from this folder):

    python simulations/two_choice/plots.py

Reads results/traces/*.npz, results/dwell_times.csv and report/runs.csv.
Writes report/figures/*.png. This file only draws; it changes no numbers.
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from measure import BOTH_HIGH_LEVEL, WIN_MARGIN, label_winners

HERE = Path(__file__).resolve().parent
TRACES = HERE / "results" / "traces"
REPORT = HERE / "report"
FIGURES = REPORT / "figures"

# Colours: one fixed colour per choice everywhere; grey for "no clear winner".
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
CHOICE1 = "#2a78d6"
CHOICE2 = "#eb6834"
NO_WINNER = "#c3c2b7"
DPI = 160

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.family": "sans-serif", "font.size": 10,
    "text.color": INK, "axes.labelcolor": INK_SECONDARY, "axes.edgecolor": AXIS,
    "xtick.color": INK_MUTED, "ytick.color": INK_MUTED, "xtick.labelcolor": INK_SECONDARY, "ytick.labelcolor": INK_SECONDARY,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "grid.linestyle": "-", "axes.axisbelow": True,
    "legend.frameon": False, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
})


def load_trace(run_id: str) -> dict[str, np.ndarray]:
    path = TRACES / f"{run_id}.npz"
    if not path.exists():
        raise SystemExit(f"Missing {path}. Run run_all.py first.")
    with np.load(path) as data:
        return {name: data[name].astype(float) for name in data.files}


def load_runs() -> list[dict]:
    with (REPORT / "runs.csv").open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def heading(fig, title: str, subtitle: str, top: float = 0.965) -> None:
    fig.text(0.012, top, title, fontsize=13, fontweight="bold", color=INK, ha="left", va="top")
    fig.text(0.012, top - 0.052 * (5.0 / fig.get_figheight()), subtitle, fontsize=9.5, color=INK_SECONDARY, ha="left", va="top")


def choice_legend(fig, y: float, with_strip: bool = True) -> None:
    handles = [Line2D([], [], color=CHOICE1, lw=2, label="Choice 1 activity (y1)"),
               Line2D([], [], color=CHOICE2, lw=2, label="Choice 2 activity (y2)")]
    if with_strip:
        handles += [Patch(color=CHOICE1, label="Choice 1 wins"), Patch(color=CHOICE2, label="Choice 2 wins"),
                    Patch(color=NO_WINNER, label="no clear winner")]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.995, y), ncol=len(handles), fontsize=9,
               handlelength=1.4, columnspacing=1.4, labelcolor=INK_SECONDARY)


def draw_activity(ax, trace, t_max: float) -> None:
    keep = trace["t"] <= t_max
    ax.plot(trace["t"][keep], trace["y1"][keep], color=CHOICE1, lw=1.5)
    ax.plot(trace["t"][keep], trace["y2"][keep], color=CHOICE2, lw=1.5)
    ax.set_xlim(0, t_max)
    ax.set_ylim(-0.04, 1.04)
    ax.set_yticks([0, 0.5, 1])
    ax.grid(axis="x", visible=False)


def draw_winner_strip(ax, trace, t_max: float) -> None:
    """A thin band coloured by who is the clear winner at each saved point."""
    keep = trace["t"] <= t_max
    labels = label_winners(trace["y1"][keep], trace["y2"][keep])
    ax.imshow(labels[np.newaxis, :], aspect="auto", interpolation="nearest", vmin=0, vmax=2,
              cmap=ListedColormap([NO_WINNER, CHOICE1, CHOICE2]), extent=(0, t_max, 0, 1))
    ax.set_yticks([])
    ax.grid(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="x", length=0)


def save(fig, name: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / name, dpi=DPI)
    plt.close(fig)
    print("wrote", (FIGURES / name).relative_to(HERE))


# ---------- the four plots ----------

def plot1_who_wins(seed: int) -> None:
    trace = load_trace(f"step3_full_seed{seed:02d}")
    t_max = float(trace["t"][-1])
    fig = plt.figure(figsize=(12, 5.6))
    grid = fig.add_gridspec(3, 1, height_ratios=[3, 2, 0.45], left=0.07, right=0.985, top=0.80, bottom=0.10, hspace=0.16)
    ax_y = fig.add_subplot(grid[0])
    ax_a = fig.add_subplot(grid[1], sharex=ax_y)
    ax_w = fig.add_subplot(grid[2], sharex=ax_y)

    draw_activity(ax_y, trace, t_max)
    ax_y.set_ylabel("activity")
    ax_a.plot(trace["t"], trace["a1"], color=CHOICE1, lw=1.5)
    ax_a.plot(trace["t"], trace["a2"], color=CHOICE2, lw=1.5)
    ax_a.set_ylabel("tiredness (a1, a2)")
    ax_a.set_ylim(0, 0.62)
    ax_a.set_yticks([0, 0.25, 0.5])
    ax_a.grid(axis="x", visible=False)
    draw_winner_strip(ax_w, trace, t_max)
    ax_w.set_ylabel("who wins", rotation=0, ha="right", va="center")
    ax_w.set_xlabel("time (model time units)")
    plt.setp(ax_y.get_xticklabels(), visible=False)
    plt.setp(ax_a.get_xticklabels(), visible=False)

    heading(fig, "Plot 1. Which choice wins over time",
            f"Full model, starter settings, seed {seed}. One choice is on at a time; the winner's tiredness rises until the other takes over.")
    choice_legend(fig, 0.875)
    save(fig, "plot1_who_wins.png")


def plot2_rarely_both_high(runs: list[dict], seeds: list[int]) -> None:
    fig = plt.figure(figsize=(7.4, 7.6))
    ax = fig.add_axes([0.11, 0.09, 0.84, 0.72])
    for seed in seeds:
        trace = load_trace(f"step3_full_seed{seed:02d}")
        labels = label_winners(trace["y1"], trace["y2"])
        for label, colour in ((0, INK_MUTED), (1, CHOICE1), (2, CHOICE2)):
            pick = labels == label
            ax.scatter(trace["y1"][pick], trace["y2"][pick], s=7, color=colour, alpha=0.25, linewidths=0, rasterized=True)
    ax.axhline(BOTH_HIGH_LEVEL, color=AXIS, lw=0.8)
    ax.axvline(BOTH_HIGH_LEVEL, color=AXIS, lw=0.8)
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.03, 1.03)
    ax.set_aspect("equal")
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_xlabel("Choice 1 activity (y1)")
    ax.set_ylabel("Choice 2 activity (y2)")
    ax.grid(False)

    rows = [r for r in runs if r["experiment"] == "step3_full"]
    share = {key: 100 * np.mean([float(r[key]) for r in rows])
             for key in ("frac_both_high", "frac_only1_high", "frac_only2_high", "frac_both_low")}
    note = dict(fontsize=10, color=INK, ha="center", va="center")
    ax.text(0.77, 0.80, f"Both high\n{share['frac_both_high']:.1f}% of the time", **note)
    ax.text(0.77, 0.16, f"Only Choice 1 high\n{share['frac_only1_high']:.1f}%", **note)
    ax.text(0.27, 0.80, f"Only Choice 2 high\n{share['frac_only2_high']:.1f}%", **note)
    ax.text(0.36, 0.40, f"Both below 0.5\n{share['frac_both_low']:.1f}%", **note)
    start = load_trace(f"step3_full_seed{seeds[0]:02d}")
    ax.annotate("starting point of every run", xy=(start["y1"][0], start["y2"][0]), xytext=(8, 0), textcoords="offset points",
                ha="left", va="center", fontsize=8.5, color=INK_SECONDARY)

    handles = [Line2D([], [], marker="o", ls="", color=CHOICE1, markersize=7, label="Choice 1 wins"),
               Line2D([], [], marker="o", ls="", color=CHOICE2, markersize=7, label="Choice 2 wins"),
               Line2D([], [], marker="o", ls="", color=INK_MUTED, markersize=7, label="no clear winner")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.09, 0.875), ncol=3, fontsize=9, labelcolor=INK_SECONDARY,
               handletextpad=0.3, columnspacing=1.4)
    heading(fig, "Plot 2. The two choices are not high at the same time",
            f"Full model, starter settings, seeds {seeds[0]}–{seeds[-1]}. Each dot is one saved moment ({len(seeds)} runs × 4001 points).\n"
            "\"High\" means activity above 0.5. Percentages are shares of all saved moments.", top=0.975)
    save(fig, "plot2_rarely_both_high.png")


def plot3_dwell_times(runs: list[dict], seeds: list[int]) -> None:
    with (HERE / "results" / "dwell_times.csv").open(encoding="utf-8", newline="") as stream:
        dwell_rows = list(csv.DictReader(stream))
    by_choice = {c: np.array([float(r["duration"]) for r in dwell_rows if r["experiment"] == "step3_full" and r["choice"] == str(c)])
                 for c in (1, 2)}
    no_noise = np.array([float(r["duration"]) for r in dwell_rows if r["experiment"] == "step2_tiredness_no_noise"])
    longest = max(by_choice[1].max(), by_choice[2].max(), no_noise.max())
    bins = np.arange(0, np.ceil(longest / 0.25) * 0.25 + 0.5, 0.25)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.9), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.06, right=0.985, top=0.76, bottom=0.12, wspace=0.06)
    for ax, choice, colour in zip(axes, (1, 2), (CHOICE1, CHOICE2)):
        durations = by_choice[choice]
        ax.hist(durations, bins=bins, color=colour, edgecolor=SURFACE, linewidth=1.2)
        ax.grid(axis="x", visible=False)
        top = ax.get_ylim()[1]
        mean, sd = durations.mean(), durations.std(ddof=1)
        ax.axvline(mean, color=INK, lw=1.2)
        ax.axvline(no_noise.mean(), color=INK_MUTED, lw=1.2)
        ax.set_title(f"Choice {choice}: {len(durations)} dwells", loc="left", fontsize=10.5, color=INK, pad=28)
        ax.annotate(f"with randomness\nmean {mean:.2f}, SD {sd:.2f}, CV {sd / mean:.2f}", xy=(mean, 1.0), xycoords=("data", "axes fraction"),
                    xytext=(-4, 4), textcoords="offset points", ha="right", va="bottom", fontsize=9, color=INK)
        ax.annotate(f"without randomness\nevery dwell ≈ {no_noise.mean():.2f}", xy=(no_noise.mean(), 1.0), xycoords=("data", "axes fraction"),
                    xytext=(4, 4), textcoords="offset points", ha="left", va="bottom", fontsize=9, color=INK_SECONDARY)
        ax.set_xlabel("dwell time (model time units)")
        ax.set_ylim(0, top)
    axes[0].set_ylabel("number of dwells")
    heading(fig, "Plot 3. How long each winner stays active",
            f"Full model, starter settings, seeds {seeds[0]}–{seeds[-1]} pooled. Bars are 0.25 time units wide. "
            "The first and last dwell of each run are left out.")
    save(fig, "plot3_dwell_times.png")


def plot4_bias(runs: list[dict]) -> None:
    rows = [r for r in runs if r["experiment"] == "step4_bias"]
    biases = sorted({float(r["bias"]) for r in rows})
    fig = plt.figure(figsize=(8.6, 5.0))
    ax = fig.add_axes([0.09, 0.12, 0.76, 0.70])
    for key, colour, name in (("frac_choice1", CHOICE1, "Choice 1"), ("frac_choice2", CHOICE2, "Choice 2")):
        per_bias = [[100 * float(r[key]) for r in rows if float(r["bias"]) == b] for b in biases]
        for b, values in zip(biases, per_bias):
            ax.scatter([b] * len(values), values, s=14, color=colour, alpha=0.3, linewidths=0)
        means = [np.mean(v) for v in per_bias]
        ax.plot(biases, means, color=colour, lw=2, marker="o", markersize=8, markeredgecolor=SURFACE, markeredgewidth=2,
                label=f"{name} wins (mean of {len(per_bias[0])} seeds)")
        ax.annotate(f"{name}\n{means[-1]:.0f}%", xy=(biases[-1], means[-1]), xytext=(10, 0), textcoords="offset points",
                    ha="left", va="center", fontsize=9.5, color=INK)
        ax.annotate(f"{means[0]:.0f}%", xy=(biases[0], means[0]), xytext=(-10, 0), textcoords="offset points",
                    ha="right", va="center", fontsize=9.5, color=INK)
    ax.set_xticks(biases)
    ax.set_xticklabels([f"{b:+.2f}" if b else "0" for b in biases])
    ax.set_xlim(biases[0] - 0.025, biases[-1] + 0.012)
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("bias  (negative helps Choice 2, positive helps Choice 1)")
    ax.set_ylabel("share of time as clear winner")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.0), fontsize=9, labelcolor=INK_SECONDARY)
    none = 100 * np.mean([float(r["frac_no_winner"]) for r in rows])
    heading(fig, "Plot 4. Bias makes the favoured choice win more",
            f"Full model, starter settings except bias. Small dots are single seeds. About {none:.0f}% of the time has no clear winner at every bias.",
            top=0.97)
    save(fig, "plot4_bias.png")


def time_plot_rows(rows: list[tuple[str, str]], title: str, subtitle: str, filename: str, t_max: float) -> None:
    """Stacked time plots, one per (label, run_id), each with its own who-wins strip."""
    n = len(rows)
    fig = plt.figure(figsize=(12, 1.75 * n + 1.6))
    top = 1 - 1.08 / fig.get_figheight()
    grid = fig.add_gridspec(2 * n, 1, height_ratios=[3, 0.42] * n, left=0.07, right=0.985, top=top,
                            bottom=0.6 / fig.get_figheight(), hspace=0.0)
    for k, (label, run_id) in enumerate(rows):
        trace = load_trace(run_id)
        ax = fig.add_subplot(grid[2 * k])
        strip = fig.add_subplot(grid[2 * k + 1], sharex=ax)
        draw_activity(ax, trace, t_max)
        draw_winner_strip(strip, trace, t_max)
        ax.set_ylabel("activity")
        ax.set_title(label, loc="left", fontsize=10.5, color=INK, pad=4)
        plt.setp(ax.get_xticklabels(), visible=False)
        ax.tick_params(axis="x", length=0)
        ax.spines["bottom"].set_visible(False)
        # leave room above each activity panel for its title
        box = ax.get_position()
        gap = 0.34 / fig.get_figheight()
        ax.set_position([box.x0, box.y0, box.width, box.height - gap])
        if k < n - 1:
            plt.setp(strip.get_xticklabels(), visible=False)
        else:
            strip.set_xlabel("time (model time units)")
    heading(fig, title, subtitle, top=1 - 0.2 / fig.get_figheight())
    choice_legend(fig, 1 - 0.78 / fig.get_figheight())
    save(fig, filename)


def main() -> None:
    runs = load_runs()
    seeds = sorted({int(r["seed"]) for r in runs if r["experiment"] == "step3_full"})
    shown = 7
    plot1_who_wins(shown)
    plot2_rarely_both_high(runs, seeds)
    plot3_dwell_times(runs, seeds)
    plot4_bias(runs)
    time_plot_rows(
        [("No competition (inhibition = 0)", f"ablation_no_competition_seed{shown:02d}"),
         ("No tiredness (tiredness = 0)", f"ablation_no_tiredness_seed{shown:02d}"),
         ("No randomness (noise_size = 0)", "ablation_no_randomness"),
         ("Full model", f"step3_full_seed{shown:02d}")],
        "Plot 5. The time plot again with one ingredient removed",
        f"Starter settings except the one named change; seed {shown}. The thin band under each panel shows the clear winner.",
        "plot5_ingredients_removed.png", t_max=100.0)
    time_plot_rows(
        [("Step 1: competition only (tiredness = 0, noise_size = 0)", "step1_competition_only"),
         ("Step 2: add tiredness (noise_size = 0)", "step2_tiredness_no_noise"),
         ("Step 3: add randomness (full model)", f"step3_full_seed{shown:02d}")],
        "Build order: adding one ingredient at a time",
        f"Starter settings except the named changes; seed {shown}. The thin band under each panel shows the clear winner.",
        "build_order.png", t_max=100.0)


if __name__ == "__main__":
    main()
