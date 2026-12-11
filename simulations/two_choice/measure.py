"""Decide who is winning and measure dwell times.

Winner rule (from the team recipe), applied at every saved point:

    y1 - y2 > 0.20   -> Choice 1 wins   (label 1)
    y2 - y1 > 0.20   -> Choice 2 wins   (label 2)
    otherwise        -> transition / no clear winner (label 0)

Dwell time, as implemented here (see README for the reasoning):

* A dwell for Choice k starts at the first saved point where k is the clear
  winner and ends when the OTHER choice becomes the clear winner.
* Its length is the time k was the clear winner during that stretch.
  Transition points are never counted as winning time, including a brief dip
  into "no clear winner" that comes back to the same choice.
* The first dwell (it starts from the hand-picked starting values, not from a
  switch) and the last dwell (cut off by the end of the run) are left out of
  the dwell statistics. They still count in the fraction-of-time numbers.
"""
from __future__ import annotations

import math

import numpy as np

WIN_MARGIN = 0.20
BOTH_HIGH_LEVEL = 0.5


def label_winners(y1: np.ndarray, y2: np.ndarray, margin: float = WIN_MARGIN) -> np.ndarray:
    """Return 1, 2 or 0 (no clear winner) for every saved point."""
    labels = np.zeros(len(y1), dtype=int)
    difference = np.asarray(y1) - np.asarray(y2)
    labels[difference > margin] = 1
    labels[difference < -margin] = 2
    return labels


def find_dwells(labels: np.ndarray, save_dt: float) -> list[dict]:
    """Split a label sequence into dwells.

    Each dwell is a dict with: choice, start_index, last_index (last clear
    point), duration (clear winning time), returns (dips into transition that
    came back to the same choice), complete (False for the first and last).
    """
    dwells: list[dict] = []
    current = None
    in_transition = False
    for index, label in enumerate(labels):
        label = int(label)
        if label == 0:
            in_transition = current is not None
            continue
        if current is not None and label == current["choice"]:
            current["points"] += 1
            current["last_index"] = index
            if in_transition:
                current["returns"] += 1
        else:
            if current is not None:
                dwells.append(current)
            current = {"choice": label, "start_index": index, "last_index": index, "points": 1, "returns": 0}
        in_transition = False
    if current is not None:
        dwells.append(current)

    for position, dwell in enumerate(dwells):
        dwell["duration"] = dwell.pop("points") * save_dt
        dwell["complete"] = 0 < position < len(dwells) - 1
    return dwells


def _mean(values: list[float]) -> float:
    return float(np.mean(values)) if values else math.nan


def summarise(y1: np.ndarray, y2: np.ndarray, save_dt: float, margin: float = WIN_MARGIN) -> dict:
    """All the numbers the team asked for, for one run."""
    labels = label_winners(y1, y2, margin)
    dwells = find_dwells(labels, save_dt)
    complete = [d for d in dwells if d["complete"]]
    durations = [d["duration"] for d in complete]
    durations_1 = [d["duration"] for d in complete if d["choice"] == 1]
    durations_2 = [d["duration"] for d in complete if d["choice"] == 2]

    high1 = np.asarray(y1) > BOTH_HIGH_LEVEL
    high2 = np.asarray(y2) > BOTH_HIGH_LEVEL

    mean = _mean(durations)
    # Sample standard deviation; needs at least two dwells.
    sd = float(np.std(durations, ddof=1)) if len(durations) >= 2 else math.nan
    cv = sd / mean if len(durations) >= 2 and mean > 0 else math.nan

    return {
        "frac_choice1": float(np.mean(labels == 1)),
        "frac_choice2": float(np.mean(labels == 2)),
        "frac_no_winner": float(np.mean(labels == 0)),
        "frac_both_high": float(np.mean(high1 & high2)),
        "frac_only1_high": float(np.mean(high1 & ~high2)),
        "frac_only2_high": float(np.mean(~high1 & high2)),
        "frac_both_low": float(np.mean(~high1 & ~high2)),
        "n_switches": max(len(dwells) - 1, 0),
        "n_dwells": len(durations),
        "mean_dwell": mean,
        "sd_dwell": sd,
        "cv_dwell": cv,
        "min_dwell": float(np.min(durations)) if durations else math.nan,
        "max_dwell": float(np.max(durations)) if durations else math.nan,
        "mean_dwell_choice1": _mean(durations_1),
        "mean_dwell_choice2": _mean(durations_2),
        "n_returns": int(sum(d["returns"] for d in dwells)),
    }
