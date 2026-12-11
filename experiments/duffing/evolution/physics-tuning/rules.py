"""The extended study's alert rule search, with the physics score named by the caller.

alerts.py fixes the Direct Physics variants to the nine precomputed ones. Its hash is part of the extended
study's frozen protocol, so it is not edited. This module reuses its scoring, objective, calibration,
nudges and resampling unchanged, and repeats only the search loop with a `variants` argument.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / "extended-study")]

import numpy as np

from alerts import (BASE_BOUNDS, BASE_INT, CAPS, GAPS, KEYS, LEAD_FLOOR, PERSISTENCE, evaluate, method_scores,
                    nudge, prepared, resample, rule_key, summarize, score_rule)

__all__ = ["CAPS", "LEAD_FLOOR", "search", "evaluate", "method_scores", "score_rule", "summarize", "rule_key"]


def space(method, variants):
    bounds, integer = list(BASE_BOUNDS), list(BASE_INT)
    if method in ("physics", "combined"):
        bounds.append((0, len(variants) - 1))
        integer.append(True)
    if method == "combined":
        bounds += [(0., 1.), (0, 1)]
        integer += [False, True]
    return bounds, integer


def decode(v, method, cap, variants):
    n = int(round(v[1]))
    rule = dict(method=method, alpha=1. if v[0] > .95 else round(float(v[0]), 4), n=n,
                k=max(1, min(n, int(np.ceil(float(v[2]) * n - 1e-9)))), gap=round(float(v[3]), 4),
                cooldown=int(round(v[4])), cap=cap)
    if method in ("physics", "combined"):
        rule["variant"] = variants[int(round(v[5]))]
    if method == "combined":
        rule["w"] = round(float(v[6]), 4)
        rule["mode"] = ("mean", "logit")[int(round(v[7]))]
    return rule


def encode(rule, variants):
    v = [min(rule["alpha"], 1.), rule["n"], rule["k"] / rule["n"], rule["gap"], rule["cooldown"]]
    if rule["method"] in ("physics", "combined"):
        v.append(variants.index(rule["variant"]))
    if rule["method"] == "combined":
        v += [rule["w"], ("mean", "logit").index(rule["mode"])]
    return v


def search(method, cap, sources, dev, variants, fuzz, de_iter, top=0, shakes=0, resamples=0, lead_floor=None, seed=0):
    """alerts.search with the physics variants given by the caller."""
    from scipy.optimize import differential_evolution
    variants = list(variants)
    rng = np.random.default_rng(seed)
    cache = {}

    def ev(rule, family):
        key = rule_key(rule)
        if key not in cache:
            value, info = evaluate(sources, dev, rule)
            cache[key] = dict(objective=value, rule=info, family=family)
        return cache[key]["objective"]

    grid_variants = {"gru": [None], "physics": variants, "combined": variants}[method]
    blends = [(w, "mean") for w in (.3, .5, .7)] if method == "combined" else [(None, None)]
    for variant in grid_variants:
        for w, mode in blends:
            for gap in GAPS:
                for persistence in PERSISTENCE:
                    rule = dict(method=method, alpha=1., k=persistence, n=persistence, gap=gap, cooldown=0, cap=cap)
                    if variant:
                        rule["variant"] = variant
                    if w is not None:
                        rule.update(w=w, mode=mode)
                    ev(rule, "grid")
    bounds, integer = space(method, variants)
    lo, hi = np.array(bounds, dtype=float).T
    for v in rng.uniform(lo, hi, (fuzz, len(lo))):
        ev(decode(v, method, cap, variants), "fuzz")
    pop = 10 * len(lo)
    init = rng.uniform(lo, hi, (pop, len(lo)))
    for i, r in enumerate(sorted(cache.values(), key=lambda r: r["objective"], reverse=True)[:pop // 2]):
        init[i] = encode(r["rule"], variants)
    differential_evolution(lambda v: -ev(decode(v, method, cap, variants), "evolution"), bounds,
                           integrality=integer, init=init, maxiter=de_iter, popsize=10, polish=False, tol=0, atol=0,
                           rng=seed + 1, updating="deferred")
    ranked = sorted(cache.values(), key=lambda r: r["objective"], reverse=True)
    out = dict(method=method, cap=cap, variants=variants, evaluated=len(cache), best=ranked[0],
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
