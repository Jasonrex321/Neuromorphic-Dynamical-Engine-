"""Rescore the final test with a second, independent implementation of the alert counting.

This script imports none of the study code (no alerts.py, search_gru.py, build_data.py or numba). It works
from the written definitions:

  - A trajectory has 128 monitored samples. Monitored sample j is time step j + 16. A drive period is 16 samples.
  - leads[j] is the number of steps from sample j to the next entry into the opposite well, or 0 if there is
    none within 16 steps.
  - An alert that starts 4 to 16 steps before an entry is timely. Each entry can be credited once.
  - An entry at step t is eligible when its whole warning window lies in the monitored interval:
    t - 16 >= 16 and t - 4 <= 143.
  - A timely first alert for an entry that is not eligible gets no credit and no penalty. Every other alert
    start that gets no credit (late, early, none ahead, or a second alert for the same entry) is uncredited.
  - Rule: optional exponential smoothing that restarts after a missing sample; an alert starts when at least
    k of the last n evaluated scores reach the threshold; it stops when the score falls below threshold - gap;
    after it stops, `cooldown` samples are skipped (the stop sample counts as the first); a missing sample
    ends any alert and clears the window and the cooldown.

It rebuilds each frozen rule's score from scores.npz and test_inputs.npz, runs every rule over all
trajectories at once (a loop over time, vectorised over trajectories, unlike the per-trajectory loop in
alerts.py), and compares the per-trajectory counts with those final_test.py saved. It then recomputes the
totals in results.json and the primary comparison with its bootstrap interval. It writes rescore.json.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OFFSET, SAMPLES, TICKS, PERIOD = 16, 128, 161, 16
LEAD_LO, LEAD_HI = 4, 16
CLIP = 1e-3
CONDITIONS = ("nominal", "high_noise", "bias", "drift")
PARTS = ("in", "out")


def eligible_ticks():
    t = np.arange(TICKS)
    return (t - LEAD_HI >= OFFSET) & (t - LEAD_LO <= OFFSET + SAMPLES - 1)


def rule_score(rule, p):
    if "source" in rule:
        return p[rule["source"]]
    if rule["method"] == "gru":
        return p["extended_gru"]
    if rule["method"] == "physics":
        return p[rule["variant"]]
    g, ph, w = p["extended_gru"], p[rule["variant"]], float(rule["w"])
    if rule["mode"] == "mean":
        return w * g + (1 - w) * ph
    g, ph = np.clip(g, CLIP, 1 - CLIP), np.clip(ph, CLIP, 1 - CLIP)
    z = w * np.log(g / (1 - g)) + (1 - w) * np.log(ph / (1 - ph))
    return 1 / (1 + np.exp(-z))


def run_rule(score, available, leads, switch, rule):
    """Per-trajectory hits, events, uncredited, alert starts, exposure, available samples; credited leads."""
    alpha = float(rule.get("alpha", 1.))
    n = int(rule.get("n", rule.get("persistence", 1)))
    k = int(rule.get("k", n))
    cooldown = int(rule.get("cooldown", 0))
    threshold, gap = float(rule["threshold"]), float(rule["gap"])
    rows = len(score)
    full = eligible_ticks()
    hits, uncredited, starts = (np.zeros(rows, np.int64) for _ in range(3))
    credited = np.zeros((rows, TICKS), bool)
    credited_leads = []
    smoothed = np.zeros(rows)
    have_smooth = np.zeros(rows, bool)
    window = np.zeros((rows, n), np.int64)  # last n evaluated scores, 1 if at or above the threshold
    active = np.zeros(rows, bool)
    wait = np.zeros(rows, np.int64)
    every = np.arange(rows)
    for j in range(SAMPLES):
        on = available[:, j]
        # a missing sample ends the alert and clears the window, the cooldown and the smoothing
        off = ~on
        active[off], wait[off], window[off], have_smooth[off] = False, 0, 0, False
        raw = np.where(on, score[:, j], 0.)
        if alpha < 1:
            smoothed = np.where(have_smooth, alpha * raw + (1 - alpha) * smoothed, raw)
            have_smooth = have_smooth | on
            value = smoothed
        else:
            value = raw
        stop = on & active & (value < threshold - gap)
        active[stop], window[stop], wait[stop] = False, 0, cooldown
        free = on & ~active
        cooling = free & (wait > 0)
        wait[cooling] -= 1
        judge = free & ~cooling
        window[judge] = np.roll(window[judge], -1, axis=1)
        window[judge, -1] = (value[judge] >= threshold)
        begin = judge & (window.sum(1) >= k)
        active[begin] = True
        starts[begin] += 1
        lead = leads[:, j]
        tick = np.clip(j + OFFSET + lead, 0, TICKS - 1)
        timely = begin & (lead >= LEAD_LO) & (lead <= LEAD_HI)
        first = timely & ~credited[every, tick]
        credited[every[first], tick[first]] = True
        good = first & full[tick]
        hits[good] += 1
        credited_leads.append(lead[good])
        uncredited[begin & ~first] += 1
    events = np.count_nonzero(switch[:, full], axis=1)
    counts = np.stack([hits, events, uncredited, starts, np.full(rows, SAMPLES), available.sum(1)], axis=1)
    return counts, np.concatenate(credited_leads)


def totals(counts, leads):
    hits, events, false, alerts, exposure, _ = counts.sum(0).tolist()
    return dict(hits=hits, events=events, uncredited=false, alerts=alerts,
                recall=hits / events, uncredited_per100=100 * false / (exposure / PERIOD),
                median_lead=float(np.median(leads)) if len(leads) else None)


def bootstrap(a, b, groups, seed, draws=10000):
    rng = np.random.default_rng(seed)
    idx = np.concatenate([rng.choice(np.flatnonzero(groups == g), (draws, np.count_nonzero(groups == g)))
                          for g in np.unique(groups)], axis=1)
    sa, sb = a[idx].sum(1), b[idx].sum(1)
    d = 100 * (sa[:, 0] / sa[:, 1] - sb[:, 0] / sb[:, 1])
    u = 100 * PERIOD * (sa[:, 2] / sa[:, 4] - sb[:, 2] / sb[:, 4])
    ta, tb = a.sum(0), b.sum(0)
    return dict(recall_pp=100 * (ta[0] / ta[1] - tb[0] / tb[1]), recall_pp_ci=np.quantile(d, [.025, .975]).tolist(),
                uncredited_per100=100 * PERIOD * (ta[2] / ta[4] - tb[2] / tb[4]),
                uncredited_per100_ci=np.quantile(u, [.025, .975]).tolist())


def main():
    protocol_bytes = (HERE / "protocol.json").read_bytes()
    protocol = json.loads(protocol_bytes)
    results = json.loads((HERE / "results.json").read_text())
    assert results["protocol_sha256"] == hashlib.sha256(protocol_bytes).hexdigest()
    saved, inputs = np.load(HERE / "scores.npz"), np.load(HERE / "test_inputs.npz")
    report = dict(rules=len(protocol["rules"]), cells=0, counts_identical=0, totals_identical=0, differences=[])
    primary_counts = {}
    for condition in CONDITIONS:
        for part in PARTS:
            key = f"{condition}_{part}"
            available = inputs[f"{key}_available"]
            leads, switch = inputs[f"{key}_leads"].astype(np.int64), inputs[f"{key}_switch"].astype(np.int64)
            p = {name.removeprefix(f"{key}_p_"): saved[name].astype(np.float64)
                 for name in saved.files if name.startswith(f"{key}_p_")}
            p |= {name.removeprefix(f"{key}_p_"): inputs[name].astype(np.float64)
                  for name in inputs.files if name.startswith(f"{key}_p_")}
            expected = results["results"][f"{condition}/{part}"]["metrics"]
            for name, rule in protocol["rules"].items():
                counts, credited = run_rule(rule_score(rule, p), available, leads, switch, rule)
                report["cells"] += 1
                same = np.array_equal(counts, saved[f"{key}_counts_{name}"])
                report["counts_identical"] += int(same)
                mine, theirs = totals(counts, credited), expected[name]
                agree = all(mine[f] == theirs[f] for f in ("hits", "events", "uncredited", "alerts", "median_lead")) \
                    and np.isclose(mine["uncredited_per100"], theirs["uncredited_per100"], rtol=0, atol=1e-12)
                report["totals_identical"] += int(agree)
                if not (same and agree):
                    rows = int((counts != saved[f"{key}_counts_{name}"]).any(1).sum())
                    report["differences"].append(dict(condition=key, rule=name, trajectories_differing=rows,
                                                      rescored=mine, reported={f: theirs[f] for f in mine}))
                if f"{condition}/{part}" == protocol["primary"]["condition"]:
                    primary_counts[name] = counts
            print(key, "rescored", flush=True)
    a, b = protocol["primary"]["comparison"].split(" - ")
    groups = inputs[f"{protocol['primary']['condition'].replace('/', '_')}_groups"]
    mine = bootstrap(primary_counts[a], primary_counts[b], groups, 20261211)
    theirs = results["primary"]["result"]
    report["primary"] = dict(rescored=mine, reported={f: theirs[f] for f in mine},
                             identical=bool(all(np.allclose(mine[f], theirs[f], rtol=0, atol=1e-9) for f in mine)))
    report["passed"] = report["counts_identical"] == report["cells"] == report["totals_identical"] \
        and report["primary"]["identical"]
    (HERE / "rescore.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"{report['counts_identical']}/{report['cells']} rule x condition cells have identical per-trajectory "
          f"counts; {report['totals_identical']} have identical totals; primary interval identical: "
          f"{report['primary']['identical']}")
    if not report["passed"]:
        raise SystemExit("the independent rescoring differs; see rescore.json")


if __name__ == "__main__":
    main()
