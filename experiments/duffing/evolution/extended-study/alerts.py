"""Alert rules: a wider rule family, three score sources, and a search with robustness checks.

A rule has these parts:
  alpha     exponential smoothing of the score (1 = no smoothing); restarts after a gap in readings
  k, n      an alert starts when at least k of the last n scores reach the threshold (k = n: n in a row)
  gap       the alert stops when the score falls below threshold - gap
  cooldown  samples after an alert stops before a new alert can start
  cap       uncredited alerts per 100 drive periods allowed when the threshold is set on the calibration split
The threshold is set on the calibration split. With alpha = 1, k = n and cooldown = 0 the rule is the same
as the start/stop rule with persistence n in search_gru.py.

The score comes from one of three methods:
  gru       the GRU ensemble
  physics   a Direct Physics variant (number of forecasts and assumed sensor noise)
  combined  a weighted mean of the GRU score and a Direct Physics score, plain or in log-odds
"""
import numpy as np
from numba import njit
from scipy.special import expit, logit

from build_data import F
from search_gru import metric

CAPS = (2., 3., 4., 5.)
LEAD_FLOOR = 10
EARLY = 8
GAPS = tuple(round(.025 * i, 3) for i in range(21))
PERSISTENCE = tuple(range(1, 13))
VARIANTS = tuple(f"physics{n}_{e}" for e in ("est10", "est17", "est25") for n in (16, 64, 256))
SPLITS = ("calibrate", "select", "shift", "high", "out")


# ------------------------------------------------------------------ scoring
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


def prepared(p, available, alpha):
    return p if alpha >= 1 else smooth(p, available, float(alpha))


def score_rule(p, record, rule, rows=None, threshold=None):
    rule = legacy(rule)
    s = prepared(p, record["available"], rule["alpha"])
    sl = slice(None) if rows is None else rows
    t = float(rule["threshold"] if threshold is None else threshold)
    return counts_ext(s[sl], record["available"][sl], record["leads"][sl], record["switch"][sl], F.FULL,
                      t, float(rule["gap"]), int(rule["k"]), int(rule["n"]), int(rule["cooldown"]))


def summarize(counts, leads):
    """metric() plus lead statistics."""
    m = metric(counts, leads)
    hits = int(leads.sum())
    m["mean_lead"] = float((np.arange(17) * leads).sum() / hits) if hits else None
    m["early_recall"] = float(leads[EARLY:].sum() / m["events"]) if m["events"] else None
    m["lead_histogram"] = leads.tolist()
    return m


def calibrate(p, record, rule):
    """Threshold with the most timely warnings on the calibration split within the rule's cap."""
    s = prepared(p, record["available"], rule["alpha"])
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


# ------------------------------------------------------------------ methods
def method_scores(rule, sources, split):
    if rule["method"] == "gru":
        return sources["gru"][split]
    ph = sources[rule["variant"]][split]
    if rule["method"] == "physics":
        return ph
    g, w = sources["gru"][split], rule["w"]
    if rule["mode"] == "mean":
        return w * g + (1 - w) * ph
    return expit(w * logit(np.clip(g, 1e-3, 1 - 1e-3)) + (1 - w) * logit(np.clip(ph, 1e-3, 1 - 1e-3)))


KEYS = ("method", "variant", "w", "mode", "alpha", "k", "n", "gap", "cooldown", "cap")
FIELDS = ("hits", "events", "recall", "uncredited_per100", "median_lead", "mean_lead", "early_recall")


def rule_key(rule):
    return tuple(rule.get(f) for f in KEYS)


def evaluate(sources, dev, rule, threshold=None):
    """Objective of search.py for one rule; threshold set on dev calibrate unless given."""
    p = {s: method_scores(rule, sources, s) for s in dev}
    t = calibrate(p["calibrate"], dev["calibrate"], rule) if threshold is None else float(threshold)
    m = {s: summarize(*score_rule(p[s], dev[s], rule, threshold=t)) for s in ("select", "shift", "high", "out")}
    value = .65 * (m["select"]["recall"] or 0) + .35 * (m["shift"]["recall"] or 0)
    value -= .045 * (.65 * max(m["select"]["uncredited_per100"] - 5, 0) + .35 * max(m["shift"]["uncredited_per100"] - 5, 0))
    sel = dev["select"]
    value -= .1 * float(np.mean((p["select"][sel["available"]] - (sel["labels"][sel["available"]] == 1)) ** 2))
    info = {k: rule[k] for k in KEYS if k in rule}
    info["threshold"] = t if np.isfinite(t) else "inf"
    info.update({s: {f: v[f] for f in FIELDS} for s, v in m.items()})
    return value, info


# ------------------------------------------------------------------ search space
BASE_BOUNDS = [(.15, 1.), (1, 16), (.05, 1.), (0., .5), (0, 32)]
BASE_INT = [False, True, False, False, True]


def space(method):
    bounds, integer = list(BASE_BOUNDS), list(BASE_INT)
    if method in ("physics", "combined"):
        bounds.append((0, len(VARIANTS) - 1))
        integer.append(True)
    if method == "combined":
        bounds += [(0., 1.), (0, 1)]
        integer += [False, True]
    return bounds, integer


def decode(v, method, cap):
    n = int(round(v[1]))
    rule = dict(method=method, alpha=1. if v[0] > .95 else round(float(v[0]), 4), n=n,
                k=max(1, min(n, int(np.ceil(float(v[2]) * n - 1e-9)))), gap=round(float(v[3]), 4),
                cooldown=int(round(v[4])), cap=cap)
    if method in ("physics", "combined"):
        rule["variant"] = VARIANTS[int(round(v[5]))]
    if method == "combined":
        rule["w"] = round(float(v[6]), 4)
        rule["mode"] = ("mean", "logit")[int(round(v[7]))]
    return rule


def encode(rule):
    v = [min(rule["alpha"], 1.), rule["n"], rule["k"] / rule["n"], rule["gap"], rule["cooldown"]]
    if rule["method"] in ("physics", "combined"):
        v.append(VARIANTS.index(rule["variant"]))
    if rule["method"] == "combined":
        v += [rule["w"], ("mean", "logit").index(rule["mode"])]
    return v


def nudge(rule, rng):
    r = dict(rule)
    r["alpha"] = 1. if rule["alpha"] >= 1 and rng.random() < .5 else float(np.clip(rule["alpha"] + rng.normal(0, .05), .15, 1.))
    r["n"] = int(np.clip(rule["n"] + rng.integers(-1, 2), 1, 16))
    r["k"] = int(np.clip(rule["k"] + rng.integers(-1, 2), 1, r["n"]))
    r["gap"] = float(np.clip(rule["gap"] + rng.normal(0, .03), 0, .5))
    r["cooldown"] = int(np.clip(rule["cooldown"] + rng.integers(-2, 3), 0, 32))
    if "w" in rule:
        r["w"] = float(np.clip(rule["w"] + rng.normal(0, .05), 0, 1))
    return r


def resample(dev, sources, rng):
    """Stratified bootstrap of development trajectories; select, shift and high share their rows."""
    idx = {}
    for group, splits in (("calibrate", ("calibrate",)), ("select", ("select", "shift", "high")), ("out", ("out",))):
        g = dev[group]["groups"]
        rows = np.concatenate([rng.choice(np.flatnonzero(g == u), int((g == u).sum())) for u in np.unique(g)])
        for s in splits:
            idx[s] = rows
    return ({s: {k: v[idx[s]] for k, v in dev[s].items()} for s in dev},
            {name: {s: a[idx[s]] for s, a in src.items()} for name, src in sources.items()})


# ------------------------------------------------------------------ search
def search(method, cap, sources, dev, fuzz, de_iter, top=0, shakes=0, resamples=0, lead_floor=None, seed=0):
    """Grid, random rules and differential evolution at one cap. With top > 0, also robustness and resampling."""
    from scipy.optimize import differential_evolution
    rng = np.random.default_rng(seed)
    cache = {}

    def ev(rule, family):
        key = rule_key(rule)
        if key not in cache:
            value, info = evaluate(sources, dev, rule)
            cache[key] = dict(objective=value, rule=info, family=family)
        return cache[key]["objective"]

    variants = {"gru": [None], "physics": list(VARIANTS), "combined": ["physics64_est10"]}[method]
    blends = [(w, "mean") for w in (.3, .5, .7)] if method == "combined" else [(None, None)]
    for variant in variants:
        for w, mode in blends:
            for gap in GAPS:
                for persistence in PERSISTENCE:
                    rule = dict(method=method, alpha=1., k=persistence, n=persistence, gap=gap, cooldown=0, cap=cap)
                    if variant:
                        rule["variant"] = variant
                    if w is not None:
                        rule.update(w=w, mode=mode)
                    ev(rule, "grid")
    bounds, integer = space(method)
    lo, hi = np.array(bounds, dtype=float).T
    for v in rng.uniform(lo, hi, (fuzz, len(lo))):
        ev(decode(v, method, cap), "fuzz")
    pop = 10 * len(lo)
    init = rng.uniform(lo, hi, (pop, len(lo)))
    for i, r in enumerate(sorted(cache.values(), key=lambda r: r["objective"], reverse=True)[:pop // 2]):
        init[i] = encode(r["rule"])
    differential_evolution(lambda v: -ev(decode(v, method, cap), "evolution"), bounds, integrality=integer,
                           init=init, maxiter=de_iter, popsize=10, polish=False, tol=0, atol=0,
                           rng=seed + 1, updating="deferred")
    ranked = sorted(cache.values(), key=lambda r: r["objective"], reverse=True)
    out = dict(method=method, cap=cap, evaluated=len(cache), best=ranked[0],
               best_by_family={f: max((r for r in cache.values() if r["family"] == f), key=lambda r: r["objective"])
                               for f in ("grid", "fuzz", "evolution")})
    if not top:
        return out

    def rule_of(r):
        return {k: r["rule"][k] for k in KEYS if k in r["rule"]}

    def robustness(candidate):
        base = rule_of(candidate)
        settings = [ev(nudge(base, rng), "nudge") for _ in range(shakes // 2)]
        p_cal = method_scores(base, sources, "calibrate")
        values = prepared(p_cal, dev["calibrate"]["available"], base["alpha"])[dev["calibrate"]["available"]]
        t0 = candidate["rule"]["threshold"]
        q0 = float(np.mean(values < t0)) if t0 != "inf" else 1.
        thresholds = [evaluate(sources, dev, base, np.quantile(values, np.clip(q0 + rng.normal(0, .01), 0, 1)))[0]
                      for _ in range(shakes - shakes // 2)]
        both = settings + thresholds
        return dict(settings_q25=float(np.quantile(settings, .25)), settings_median=float(np.median(settings)),
                    threshold_q25=float(np.quantile(thresholds, .25)), threshold_median=float(np.median(thresholds)),
                    q05=float(np.quantile(both, .05)), q25=float(np.quantile(both, .25)),
                    median=float(np.median(both)))

    def robust_choice(pool):
        candidates = list({rule_key(rule_of(r)): r for r in pool}.values())[:top]
        for c in candidates:
            c["nudged"] = robustness(c)
        return max(candidates, key=lambda c: c["nudged"]["q25"]), candidates

    chosen, candidates = robust_choice(ranked)
    out["chosen"] = chosen
    out["candidates"] = [dict(objective=c["objective"], rule=c["rule"], nudged=c["nudged"]) for c in candidates]
    if lead_floor is not None:
        feasible = [r for r in ranked if r["family"] != "nudge" and (r["rule"]["select"]["median_lead"] or 0) >= lead_floor]
        if feasible:
            out["lead_protected"], _ = robust_choice(feasible)
    # stability: re-select among the candidates on resampled development data
    wins, ranks, values = {}, [], []
    chosen_key = rule_key(rule_of(chosen))
    for _ in range(resamples):
        rdev, rsrc = resample(dev, sources, rng)
        scored = sorted(((evaluate(rsrc, rdev, rule_of(c))[0], rule_key(rule_of(c))) for c in candidates), reverse=True)
        wins[scored[0][1]] = wins.get(scored[0][1], 0) + 1
        order = [k for _, k in scored]
        ranks.append(order.index(chosen_key) + 1)
        values.append(next(v for v, k in scored if k == chosen_key))
    if resamples:
        out["resampling"] = dict(resamples=resamples, chosen_wins=wins.get(chosen_key, 0),
                                 chosen_rank_median=float(np.median(ranks)), chosen_in_top5=int(np.sum(np.array(ranks) <= 5)),
                                 chosen_objective_q05=float(np.quantile(values, .05)),
                                 chosen_objective_q95=float(np.quantile(values, .95)),
                                 distinct_winners=len(wins))
    return out
