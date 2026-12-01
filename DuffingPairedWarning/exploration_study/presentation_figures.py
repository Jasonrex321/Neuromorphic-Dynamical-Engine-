"""Render the course presentation figures from the verified confirmation run."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np

from exploration_study import run_exploration as run
from exploration_study import scenarios
from exploration_study.verify_exploration import replay

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter


INK = "#17283a"
MUTED = "#4c6276"
GRID = "#dbe4eb"
TEAL = "#087d75"
BLUE = "#2d5baf"
AMBER = "#a54c17"


def style():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 12,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": GRID,
            "axes.axisbelow": True,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "grid.color": GRID,
            "grid.linewidth": 0.7,
            "savefig.facecolor": "white",
        }
    )


def example(run_dir, output):
    arm = "feedforward16"
    row = run.as_json(run_dir / "protocol.json")["seed_manifest"]["confirmation"][0]
    threshold = float(run.as_json(run_dir / "calibration_lock.json")["thresholds"][arm])
    with np.load(run_dir / "ordinary.npz", allow_pickle=False) as data:
        size = row["count"]
        valid, well, leads, entries, score, counts = (
            data[name][:size]
            for name in (
                "available",
                "well",
                "leads",
                "switch",
                f"score_{arm}",
                f"count_{arm}",
            )
        )
    active = valid & (score >= threshold)
    starts = active & ~np.pad(active[:, :-1], ((0, 0), (1, 0)))
    claimed = set()
    candidates = []
    for i, j in zip(*np.nonzero(starts), strict=True):
        tick = j + 16
        lead = int(leads[i, j])
        target = tick + lead
        claim = (i, target)
        if 4 <= lead <= 16 and claim not in claimed:
            claimed.add(claim)
            if 36 <= target < 138 and 33 <= tick:
                candidates.append((abs(lead - 12), i, tick, target))
    _, i, alert, event = min(candidates)
    np.testing.assert_array_equal(
        replay(score, valid, entries, leads, threshold)[0], counts
    )
    assert entries[i, event] == -well[i, alert - 16]
    _, truth, _, noise, _, _, _, _ = scenarios.raw(row, "ordinary", verify=True)
    norm = run.as_json(run.BASELINE / "lock.json")["normalization"]
    observed = truth[i, :, 0] + 0.1 * norm["scale"] * noise[i]
    coords = (np.arange(len(observed)) - event) / 16
    decision = (alert - event) / 16
    left, right = -1.35, 0.58
    mask = (coords >= left) & (coords <= right)
    z = coords[16:144]
    use = (z >= left) & (z <= right)
    fig, (track, risk) = plt.subplots(
        2,
        1,
        figsize=(9.6, 5.6),
        sharex=True,
        gridspec_kw={"height_ratios": [1.45, 1], "hspace": 0.18},
    )
    fig.subplots_adjust(left=0.11, right=0.96, top=0.77, bottom=0.13)
    fig.text(
        0.11,
        0.95,
        "Early warning before a well transition",
        fontsize=22,
        weight="bold",
    )
    fig.text(
        0.11, 0.892, "One held-out trajectory with a credited warning", color=MUTED
    )
    for ax in (track, risk):
        ax.axvspan(-1, -0.25, color=TEAL, alpha=0.08, linewidth=0)
        ax.axvline(decision, color=TEAL, linestyle="--", linewidth=1.7)
        ax.axvline(0, color=AMBER, linewidth=1.5)
        ax.grid(axis="y")
    track.axhline(0.4, color=MUTED, linestyle=":", linewidth=1)
    track.axhline(-0.4, color=MUTED, linestyle=":", linewidth=1)
    track.plot(
        coords[mask],
        truth[i, mask, 0],
        color=INK,
        linewidth=2.3,
        label="Simulated displacement",
    )
    track.scatter(
        coords[mask],
        observed[mask],
        color=BLUE,
        s=20,
        alpha=0.62,
        label="Noisy readings",
    )
    track.scatter([0], [truth[i, event, 0]], s=55, color=AMBER, zorder=5)
    track.set_ylabel("Displacement")
    track.legend(
        loc="lower left",
        bbox_to_anchor=(0, 1.01),
        ncols=2,
        fontsize=10,
        frameon=False,
    )
    risk.axhline(threshold, color=MUTED, linestyle=":", linewidth=1.4)
    risk.plot(z[use], score[i, use], color=TEAL, linewidth=2.3)
    risk.scatter([decision], [score[i, alert - 16]], color=TEAL, s=54, zorder=5)
    risk.text(
        0.56,
        min(0.96, threshold + 0.06),
        "Locked threshold",
        color=MUTED,
        ha="right",
        fontsize=9,
    )
    risk.set(
        ylim=(0, 1.04),
        ylabel="Warning score",
        xlabel="Drive periods relative to the well entry",
        xlim=(left, right),
    )
    risk.set_xticks([-1.25, -1, -0.75, -0.5, -0.25, 0, 0.25, 0.5])
    track.text(
        decision,
        0.96,
        f"Warning  {(event - alert) / 16:g} periods ahead",
        transform=track.get_xaxis_transform(),
        va="top",
        ha="right",
        color=TEAL,
        fontsize=10,
    )
    track.text(
        0.02,
        0.96,
        "Opposite-well entry",
        transform=track.get_xaxis_transform(),
        va="top",
        ha="left",
        color=AMBER,
        fontsize=10,
    )
    fig.savefig(output, dpi=190)
    plt.close(fig)


def comparison(run_dir, output):
    ordinary = run.as_json(run_dir / "results.json")["ordinary"]["arms"]
    specs = (
        ("adaptive", "Adaptive physics", MUTED, (-10, 12), "right"),
        ("gru_obs16", "Recurrent, readings only", MUTED, (-10, 10), "right"),
        ("gru16", "Recurrent + physics", BLUE, (-12, -22), "right"),
        ("feedforward16", "Feed-forward + physics", TEAL, (-12, 10), "right"),
        ("physics_features", "Physics features only", AMBER, (10, -10), "left"),
    )
    fig, ax = plt.subplots(figsize=(9.6, 5.25))
    fig.subplots_adjust(left=0.11, right=0.96, top=0.78, bottom=0.16)
    fig.text(
        0.11,
        0.94,
        "Timely warnings at the locked operating points",
        fontsize=22,
        weight="bold",
    )
    fig.text(
        0.11, 0.87, "Held-out single oscillator  •  482 eligible entries", color=MUTED
    )
    ax.axvspan(0, 5, color=TEAL, alpha=0.065, linewidth=0)
    ax.axvline(5, color=MUTED, linestyle="--", linewidth=1.3)
    ax.text(5.1, 97, "Pooled limit", color=MUTED, fontsize=10, va="top")
    for key, name, color, offset, alignment in specs:
        m = ordinary[key]
        x = m["uncredited_per_100_periods"]
        y = 100 * m["hits"] / m["events"]
        ax.scatter(
            x, y, color=color, edgecolors="white", linewidths=1.2, s=105, zorder=3
        )
        ax.annotate(
            f"{name}  ·  {m['hits']}/{m['events']}",
            (x, y),
            xytext=offset,
            textcoords="offset points",
            ha=alignment,
            color=color,
            fontsize=10,
        )
    ax.set(
        xlim=(0, 7.45),
        ylim=(40, 100),
        xlabel="Uncredited warnings per 100 monitored drive periods",
        ylabel="Share of transitions warned in time",
    )
    ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
    ax.grid(axis="y")
    fig.savefig(output, dpi=190)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    style()
    example(args.run, args.output / "duffing-warning-example.png")
    comparison(args.run, args.output / "duffing-warning-comparison.png")
