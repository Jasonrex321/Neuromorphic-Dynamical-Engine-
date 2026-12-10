"""A wider family of alert rules, and a search over it.

A rule has these parts:
  alpha     exponential smoothing of the score (1 = no smoothing); restarts after a gap in readings
  k, n      an alert starts when at least k of the last n scores reach the threshold (k = n: n in a row)
  gap       the alert stops when the score falls below threshold - gap
  cooldown  samples after an alert stops before a new alert can start
  cap       uncredited alerts per 100 drive periods allowed when the threshold is set on the calibration split
The threshold itself is always set on the calibration split. With alpha = 1, k = n and cooldown = 0 the
rule is the same as the start/stop rule with persistence n in search_gru.py.
"""
import numpy as np
from numba import njit

from build_data import F
from search_gru import metric


@njit(cache=False)
def smooth(scores, available, alpha):
    out = np.full(scores.shape, np.nan)
    for row in range(scores.shape[0]):
        started = False
        value = 0.
        for j in range(scores.shape[1]):
            if not available[row, j]:
                started = False
                continue
            value = scores[row, j] if not started else alpha * scores[row, j] + (1 - alpha) * value
            started = True
            out[row, j] = value
    return out


@njit(cache=False)
def counts_ext(scores, available, leads, switch, full, threshold, gap, k, n, cooldown):
    counts = np.zeros((len(scores), 6), dtype=np.int64)
    lead_counts = np.zeros(17, dtype=np.int64)
    window = np.zeros(n, dtype=np.int64)
    for row in range(len(scores)):
        used = np.zeros(switch.shape[1], dtype=np.bool_)
        counts[row, 1] = np.count_nonzero(switch[row, full])
        counts[row, 4] = scores.shape[1]
        active, filled, above, wait = False, 0, 0, 0
        for j in range(scores.shape[1]):
            if not available[row, j]:
                active, filled, above, wait = False, 0, 0, 0
                continue
            counts[row, 5] += 1
            value = scores[row, j]
            if active and value < threshold - gap:
                active, filled, above, wait = False, 0, 0, cooldown
            if active:
                continue
            if wait > 0:
                wait -= 1
                continue
            hit = 1 if value >= threshold else 0
            slot = filled % n
            if filled >= n:
                above -= window[slot]
            window[slot] = hit
            above += hit
            filled += 1
            if above < k:
                continue
            active = True
            counts[row, 3] += 1
            lead = leads[row, j]
            true_tick = j + 16 + lead
            if 4 <= lead <= 16 and not used[true_tick]:
                used[true_tick] = True
                if full[true_tick]:
                    counts[row, 0] += 1
                    lead_counts[lead] += 1
            else:
                counts[row, 2] += 1
    return counts, lead_counts


def legacy(rule):
    """Express a start/stop rule from the earlier studies in this family."""
    if "n" in rule:
        return rule
    p = int(rule["persistence"])
    return dict(rule, alpha=1., k=p, n=p, cooldown=0)


def score_rule(p, record, rule, rows=None):
    rule = legacy(rule)
    s = p if rule["alpha"] >= 1 else smooth(p, record["available"], float(rule["alpha"]))
    sl = slice(None) if rows is None else rows
    return counts_ext(s[sl], record["available"][sl], record["leads"][sl], record["switch"][sl], F.FULL,
                      float(rule["threshold"]), float(rule["gap"]), int(rule["k"]), int(rule["n"]), int(rule["cooldown"]))


def calibrate(p, record, rule):
    """Threshold with the most timely warnings on the calibration split within the rule's cap."""
    s = p if rule["alpha"] >= 1 else smooth(p, record["available"], float(rule["alpha"]))
    values = s[record["available"]]
    grid = np.r_[np.unique(np.quantile(values, np.r_[np.linspace(0, .9, 24), np.linspace(.9, 1, 81)])), np.inf]
    best = (-1, 0, 0.)
    for t in grid:
        c, _ = counts_ext(s, record["available"], record["leads"], record["switch"], F.FULL, t,
                          float(rule["gap"]), int(rule["k"]), int(rule["n"]), int(rule["cooldown"]))
        hits, _, false, _, exposure, _ = c.sum(0)
        if 1600 * false <= rule["cap"] * exposure and (hits, -false, t) > best:
            best = int(hits), -int(false), float(t)
    return best[2]


def evaluate(p, dev, rule):
    """The objective of search.py and experiments.py for one rule, with its threshold set on dev calibrate."""
    rule = dict(rule, threshold=calibrate(p["calibrate"], dev["calibrate"], rule))
    m = {k: metric(*score_rule(p[k], dev[k], rule)) for k in ("select", "shift", "high", "out")}
    value = .65 * (m["select"]["recall"] or 0) + .35 * (m["shift"]["recall"] or 0)
    value -= .045 * (.65 * max(m["select"]["uncredited_per100"] - 5, 0) + .35 * max(m["shift"]["uncredited_per100"] - 5, 0))
    sel = dev["select"]
    value -= .1 * float(np.mean((p["select"][sel["available"]] - (sel["labels"][sel["available"]] == 1)) ** 2))
    if not np.isfinite(rule["threshold"]):
        rule["threshold"] = "inf"
    return value, dict(rule, **{k: {f: v[f] for f in ("hits", "events", "recall", "uncredited_per100", "median_lead")}
                                for k, v in m.items()})


CAPS = (2., 3., 4., 5.)
# vector: alpha, n, k fraction, gap, cooldown, cap index
BOUNDS = [(.15, 1.), (1, 16), (.05, 1.), (0., .5), (0, 32), (0, 3)]
INTEGER = [False, True, False, False, True, True]


def decode(v):
    alpha = 1. if v[0] > .95 else round(float(v[0]), 4)
    n = int(round(v[1]))
    k = max(1, min(n, int(np.ceil(float(v[2]) * n - 1e-9))))
    return dict(alpha=alpha, n=n, k=k, gap=round(float(v[3]), 4), cooldown=int(round(v[4])),
                cap=CAPS[int(round(v[5]))])


def rule_key(rule):
    return tuple(rule[f] for f in ("alpha", "k", "n", "gap", "cooldown", "cap"))
