"""Extended study on development data only: how much data, which noise mix, what range of
oscillator settings, which network, how many seeds, and which Direct Physics settings.

Stages (each resumes from results.jsonl):
  data      training set size: settings x trajectories per setting, for two network settings
  noise     share of training trajectories also given at high sensor noise
  range     training settings inside the usual range or a wider one, at equal size
  arch      a new differential evolution search of network settings on the chosen data
  ensemble  1, 2, 4 and 8 seeds for the chosen network
  physics   number of forecasts x assumed sensor noise for Direct Physics, same rule grid
  freeze    picks the best of each method and writes protocol.json for final_test.py
All tuning uses dev_calibrate (threshold), dev_select and its shifted copy (objective).
"""
import argparse
import datetime
import hashlib
import json
import multiprocessing as mp
import os
import sys
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = Path(__file__).resolve().parent
EVO = HERE.parent
sys.path[:0] = [str(EVO), str(EVO / "scaled-search"), str(HERE)]

import numpy as np
import torch
from scipy.optimize import differential_evolution

import alerts as A
import data as D
import search as S
from search_gru import metric, score, unpack

LOG = HERE / "results.jsonl"
CKPT = HERE / "checkpoints"
GAPS, PERSISTENCE = S.GAPS, S.PERSISTENCE
EPOCHS = 14


# ------------------------------------------------------------------ rules and objective
def calibrate(p, record, gap, persistence, cap=4.):
    values = p[record["available"]]
    grid = np.r_[np.unique(np.quantile(values, np.r_[np.linspace(0, .9, 24), np.linspace(.9, 1, 81)])), np.inf]
    best = (-1, 0, 0.)
    for t in grid:
        counts, _ = score(p, record, t, gap, persistence)
        hits, _, false, _, exposure, _ = counts.sum(0)
        if 1600 * false <= cap * exposure and (hits, -false, t) > best:
            best = int(hits), -int(false), float(t)
    return best[2]


def evaluate_rule(p, dev, gap, persistence, cap=4.):
    """Objective of search.py; threshold from dev_calibrate, scored on dev_select and its shifted copy."""
    threshold = calibrate(p["calibrate"], dev["calibrate"], gap, persistence, cap)
    m = {k: metric(*score(p[k], dev[k], threshold, gap, persistence)) for k in ("select", "shift", "high", "out")}
    value = .65 * (m["select"]["recall"] or 0) + .35 * (m["shift"]["recall"] or 0)
    value -= .045 * (.65 * max(m["select"]["uncredited_per100"] - 5, 0) + .35 * max(m["shift"]["uncredited_per100"] - 5, 0))
    sel = dev["select"]
    value -= .1 * float(np.mean((p["select"][sel["available"]] - (sel["labels"][sel["available"]] == 1)) ** 2))
    return value, dict(threshold=threshold if np.isfinite(threshold) else "inf", gap=gap, persistence=persistence,
                       cap=cap, **{k: {f: v[f] for f in ("hits", "events", "recall", "uncredited_per100", "median_lead")}
                                   for k, v in m.items()})


def best_rule(p, dev, cap=4.):
    best = (-np.inf, None)
    for gap in GAPS:
        for persistence in PERSISTENCE:
            value, info = evaluate_rule(p, dev, gap, persistence, cap)
            if value > best[0]:
                best = value, info
    return best


def dev_sets(est="est10"):
    return {"calibrate": D.load(f"dev_calibrate_nominal_{est}"), "select": D.load(f"dev_select_nominal_{est}"),
            "shift": D.load(f"dev_select_shift_{est}"), "high": D.load(f"dev_select_high_{est}"),
            "out": D.load(f"dev_out_nominal_{est}")}


# ------------------------------------------------------------------ training data
POOL_SETTINGS = {"in": 88, "wide": 44}


def training_record(pools, spec):
    """spec: pool, settings (first k Sobol settings), per (first m trajectories each), high (share also at high noise)."""
    nominal, high = pools[spec["pool"]]
    setting = np.array([int(g.rsplit("_", 1)[1]) for g in nominal["groups"]])
    index = np.arange(len(setting)) % 32
    keep = (setting < spec["settings"]) & (index < spec["per"])
    parts = [D.subset(nominal, keep)]
    n_high = int(round(spec["high"] * spec["per"]))
    if n_high:
        parts.append(D.subset(high, (setting < spec["settings"]) & (index < n_high)))
    return D.merge(parts) if len(parts) > 1 else parts[0]


# ------------------------------------------------------------------ worker side
POOLS = DEV = None


def worker_init():
    global POOLS, DEV
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    POOLS = {name: (D.load(f"pool_{name}_nominal"), D.load(f"pool_{name}_high")) for name in POOL_SETTINGS}
    DEV = dev_sets()


def fit_job(args):
    """Train one seed and return its development probabilities."""
    cfg, spec, seed, epochs, name = args
    cfg = replace(cfg, augmentation=False)
    train = training_record(POOLS, spec)
    model, info = S.fit(cfg, {"train": train, "select": DEV["select"]}, seed, epochs)
    p = {k: S.probability(model, rec) for k, rec in DEV.items()}
    torch.save(model.state_dict(), CKPT / f"{name}_{seed}.pt")
    info.update(train_trajectories=int(len(train["available"])), train_samples=int(len(train["history"])))
    return name, seed, (None if any(v is None for v in p.values()) else p), info


def score_cell(stage, cfg, spec, seeds, probs, training, ensembles):
    out = dict(stage=stage, cfg=asdict(cfg), spec=spec, seeds=list(seeds), training=training)
    if any(p is None for p in probs):
        return out | dict(objective=-1., failed=True)
    singles = [best_rule(p, DEV) for p in probs]
    out["single_seed_objectives"] = [v for v, _ in singles]
    for size in ensembles:
        if size == 1:
            value, rule = singles[0]
        else:
            value, rule = best_rule({k: np.mean([p[k] for p in probs[:size]], axis=0) for k in DEV}, DEV)
        out[f"ensemble_{size}"] = dict(objective=value, rule=rule)
    out["objective"] = out[f"ensemble_{ensembles[-1]}"]["objective"]
    return out


def cell_key(stage, cfg, spec):
    return hashlib.sha256(json.dumps([stage, asdict(cfg), spec], sort_keys=True).encode()).hexdigest()[:16]


# ------------------------------------------------------------------ parent side
class Log:
    def __init__(self):
        self.rows = [json.loads(line) for line in LOG.read_text().splitlines()] if LOG.exists() else []

    def get(self, stage, cfg, spec):
        k = cell_key(stage, cfg, spec)
        return next((r for r in self.rows if r.get("key") == k), None)

    def add(self, row):
        row["key"] = cell_key(row["stage"], S.Config(**row["cfg"]), row["spec"])
        self.rows.append(row)
        with LOG.open("a") as f:
            f.write(json.dumps(row, allow_nan=False) + "\n")


def run_cells(pool, log, cells):
    """cells: (stage, cfg, spec, seeds, epochs, ensembles). Every seed is a separate parallel job."""
    todo = {cell_key(c[0], c[1], c[2]): c for c in cells if log.get(c[0], c[1], c[2]) is None}
    jobs = [(c[1], c[2], seed, c[4], name) for name, c in todo.items() for seed in c[3]]
    results = {name: {} for name in todo}
    start = perf_counter()
    for name, seed, p, info in pool.imap_unordered(fit_job, jobs):
        results[name][seed] = (p, info)
        stage, cfg, spec, seeds, _, ensembles = todo[name]
        if len(results[name]) == len(seeds):
            done = results.pop(name)
            parts = [done[s] for s in seeds]
            row = score_cell(stage, cfg, spec, seeds, [a for a, _ in parts], [b for _, b in parts], ensembles)
            log.add(row)
            print(f"  {stage} {round(row['objective'], 4)} spec={spec} cfg={short(row['cfg'])} "
                  f"[{perf_counter() - start:.0f}s]", flush=True)
    return [log.get(c[0], c[1], c[2]) for c in cells]


def short(cfg):
    return {k: cfg[k] for k in ("width", "history", "features", "head", "layers")}


SEEDS = (941001, 941002, 941003)


def scaled_configs():
    """Best promoted settings from the scaled search, plus the original default network."""
    rows = [json.loads(l) for l in (EVO / "scaled-search" / "trials.jsonl").read_text().splitlines()]
    promoted = sorted((r for r in rows if r["stage"] == "promote"), key=lambda r: r["objective"], reverse=True)
    if not promoted:
        raise SystemExit("the scaled search has not finished its promotion stage")
    # augmentation in search.py meant a separate high-noise set; here the noise stage sets that mix explicitly
    return {"scaled_best": replace(S.Config(**promoted[0]["cfg"]), augmentation=False),
            "default": S.Config(features="spf")}


def stage_data(pool, log):
    configs = scaled_configs()
    jobs = [("data", cfg, dict(pool="in", settings=k, per=m, high=0.), SEEDS, EPOCHS, (1, 3))
            for cfg in configs.values() for k in (11, 22, 44, 88) for m in (8, 16, 32)]
    rows = run_cells(pool, log, jobs)
    return max(rows, key=lambda r: r["objective"])


def stage_noise(pool, log, base):
    cfg, spec = S.Config(**base["cfg"]), base["spec"]
    jobs = [("noise", cfg, dict(spec, high=f), SEEDS, EPOCHS, (1, 3)) for f in (.25, .5, 1.)]
    rows = run_cells(pool, log, jobs) + [base]
    return max(rows, key=lambda r: r["objective"])


def stage_range(pool, log, base):
    cfg, spec = S.Config(**base["cfg"]), base["spec"]
    jobs = [("range", cfg, dict(spec, pool=p, settings=44, per=32), SEEDS, EPOCHS, (1, 3)) for p in ("in", "wide")]
    rows = run_cells(pool, log, jobs)
    print("  range: in-range", rows[0]["ensemble_3"]["rule"]["out"], "wide", rows[1]["ensemble_3"]["rule"]["out"])
    return rows, max(rows + [base], key=lambda r: r["objective"])


def stage_arch(pool, log, base, generations, popsize):
    spec = base["spec"]
    rng = np.random.default_rng(941101)
    bounds = [(lo, hi) for _, lo, hi, _ in S.SPACE]
    n = popsize * len(S.SPACE)
    init = np.array([[lo + (hi - lo) * (rng.permutation(n)[i] + rng.random()) / n for (lo, hi) in bounds] for i in range(n)])
    seed_cfg = S.Config(**base["cfg"])
    init[0] = (seed_cfg.width, seed_cfg.history, S.FEATURES.index(seed_cfg.features), S.HEADS.index(seed_cfg.head),
               int(seed_cfg.augmentation), seed_cfg.layers, int(np.log2(seed_cfg.batch)), seed_cfg.dropout,
               seed_cfg.log_lr, seed_cfg.log_wd, seed_cfg.log_positive_weight)
    generation = [0]

    def mapper(_f, vectors):
        cfgs = [replace(S.decode(v), augmentation=False) for v in vectors]
        rows = run_cells(pool, log, [("arch", c, spec, SEEDS[:1], 8, (1,)) for c in dict.fromkeys(cfgs)])
        by = {cell_key("arch", S.Config(**r["cfg"]), spec): r["objective"] for r in rows}
        print(f"arch generation {generation[0]}: best {max(by.values()):.4f}", flush=True)
        generation[0] += 1
        return [-by[cell_key("arch", c, spec)] for c in cfgs]

    differential_evolution(lambda v: 0., bounds, integrality=[i for *_, i in S.SPACE], init=init,
                           maxiter=generations, popsize=popsize, workers=mapper, updating="deferred",
                           polish=False, tol=0, atol=0, rng=941102, mutation=(.5, 1.), recombination=.7)
    screened = sorted((r for r in log.rows if r["stage"] == "arch" and r["spec"] == spec),
                      key=lambda r: r["objective"], reverse=True)
    finalists = list(dict.fromkeys(S.Config(**r["cfg"]) for r in screened))[:6]
    rows = run_cells(pool, log, [("arch_final", c, spec, SEEDS, EPOCHS, (1, 3)) for c in finalists])
    return max(rows + [base], key=lambda r: r["objective"])


def stage_ensemble(pool, log, base):
    seeds = tuple(941001 + i for i in range(8))
    cfg = S.Config(**base["cfg"])
    return run_cells(pool, log, [("ensemble", cfg, base["spec"], seeds, EPOCHS, (1, 2, 4, 8))])[0]


def stage_physics():
    out = {}
    for est in ("est10", "est17", "est25"):
        dev = dev_sets(est)
        for nodes in (16, 64, 256):
            p = {k: unpack(v[f"physics{nodes}"], v).astype(np.float64) for k, v in dev.items()}
            value, rule = best_rule(p, dev)
            out[f"physics{nodes}_{est}"] = dict(objective=value, rule=rule, nodes=nodes, estimator=est)
            print(f"  physics {nodes:3d} {est}: {value:.4f} select {rule['select']['hits']}/{rule['select']['events']} "
                  f"alerts {rule['select']['uncredited_per100']:.2f} high {rule['high']['recall']:.3f} "
                  f"{rule['high']['uncredited_per100']:.2f}", flush=True)
    return out


# ------------------------------------------------------------------ alert rules
def _perturb(rule, rng):
    r = dict(rule)
    r["alpha"] = 1. if rule["alpha"] >= 1 and rng.random() < .5 else float(np.clip(rule["alpha"] + rng.normal(0, .05), .15, 1.))
    r["n"] = int(np.clip(rule["n"] + rng.integers(-1, 2), 1, 16))
    r["k"] = int(np.clip(rule["k"] + rng.integers(-1, 2), 1, r["n"]))
    r["gap"] = float(np.clip(rule["gap"] + rng.normal(0, .03), 0, .5))
    r["cooldown"] = int(np.clip(rule["cooldown"] + rng.integers(-2, 3), 0, 32))
    return r


def alert_search(task):
    """Grid, random fuzzing and differential evolution over the alert rule family for one method."""
    name, kind, arg, fuzz, de_iter, top, shakes = task
    if kind == "gru":
        with np.load(arg) as f:
            p = {k: f[k] for k in f.files}
        dev = dev_sets()
    else:
        nodes, est = arg
        dev = dev_sets(est)
        p = {k: unpack(v[f"physics{nodes}"], v).astype(np.float64) for k, v in dev.items()}
    cache, start = {}, perf_counter()

    def ev(rule, family):
        key = A.rule_key(rule)
        if key not in cache:
            value, info = A.evaluate(p, dev, rule)
            cache[key] = dict(objective=value, rule=info, family=family)
        return cache[key]["objective"]

    for cap in A.CAPS:
        for gap in GAPS:
            for persistence in PERSISTENCE:
                ev(dict(alpha=1., k=persistence, n=persistence, gap=gap, cooldown=0, cap=cap), "grid")
    rng = np.random.default_rng(941201)
    lo, hi = np.array(A.BOUNDS).T
    for v in rng.uniform(lo, hi, (fuzz, len(lo))):
        ev(A.decode(v), "fuzz")
    ranked = sorted(cache.values(), key=lambda r: r["objective"], reverse=True)
    pop = 10 * len(lo)
    init = rng.uniform(lo, hi, (pop, len(lo)))
    for i, r in enumerate(ranked[:pop // 2]):
        rr = r["rule"]
        init[i] = (min(rr["alpha"], 1.), rr["n"], rr["k"] / rr["n"], rr["gap"], rr["cooldown"], A.CAPS.index(rr["cap"]))
    from scipy.optimize import differential_evolution as de
    de(lambda v: -ev(A.decode(v), "evolution"), A.BOUNDS, integrality=A.INTEGER, init=init, maxiter=de_iter,
       popsize=10, polish=False, tol=0, atol=0, rng=941202, updating="deferred")
    ranked = sorted(cache.values(), key=lambda r: r["objective"], reverse=True)
    candidates = list({A.rule_key(r["rule"]): r for r in ranked[:top]}.values())
    # robustness: nudge each candidate's settings and keep the one whose lower quartile objective is highest
    for c in candidates:
        base = {f: c["rule"][f] for f in ("alpha", "k", "n", "gap", "cooldown", "cap")}
        values = [ev(_perturb(base, rng), "perturbation") for _ in range(shakes)]
        c["perturbed"] = dict(q05=float(np.quantile(values, .05)), q25=float(np.quantile(values, .25)),
                              median=float(np.median(values)), drop_median=c["objective"] - float(np.median(values)))
    chosen = max(candidates, key=lambda c: c["perturbed"]["q25"])
    best_of = {fam: max((r for r in cache.values() if r["family"] == fam), key=lambda r: r["objective"])
               for fam in ("grid", "fuzz", "evolution")}
    legacy = max((r for r in cache.values() if r["family"] == "grid" and r["rule"]["cap"] == 4.),
                 key=lambda r: r["objective"])
    print(f"  alerts {name}: {len(cache)} rules in {perf_counter() - start:.0f}s; grid cap 4 {legacy['objective']:.4f}, "
          f"best {ranked[0]['objective']:.4f}, chosen {chosen['objective']:.4f} "
          f"(nudged q25 {chosen['perturbed']['q25']:.4f})", flush=True)
    return name, dict(chosen=chosen, top=candidates, best_by_family=best_of, legacy_grid_cap4=legacy,
                      evaluated=len(cache), seconds=perf_counter() - start)


def stage_alerts(ensemble, size, workers, fuzz=20000, de_iter=100, top=50, shakes=200):
    n = int(size.split("_")[1])
    cfg = S.Config(**ensemble["cfg"])
    key = cell_key("ensemble", cfg, ensemble["spec"])
    models = []
    for seed in ensemble["seeds"][:n]:
        m = S.Model(cfg)
        m.load_state_dict(torch.load(CKPT / f"{key}_{seed}.pt", weights_only=True))
        models.append(m.eval())
    probs = {k: np.mean([S.probability(m, rec) for m in models], axis=0) for k, rec in DEV.items()}
    path = D.CACHE / "alert_gru_probs.npz"
    np.savez(path, **probs)
    tasks = [("gru", "gru", str(path), fuzz, de_iter, top, shakes)]
    tasks += [(f"physics{nodes}_{est}", "physics", (nodes, est), fuzz, de_iter, top, shakes)
              for est in ("est10", "est17", "est25") for nodes in (16, 64, 256)]
    with mp.get_context("spawn").Pool(workers) as pool:
        out = dict(pool.imap_unordered(alert_search, tasks))
    (HERE / "alert_search.json").write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--arch-generations", type=int, default=10)
    parser.add_argument("--arch-popsize", type=int, default=2)
    args = parser.parse_args()
    if (HERE / "results.json").exists():
        raise SystemExit("results.json exists: the final test has already been run")
    CKPT.mkdir(exist_ok=True)
    global DEV
    DEV = dev_sets()
    log = Log()
    started = perf_counter()
    with mp.get_context("spawn").Pool(args.workers, initializer=worker_init) as pool:
        print("stage data", flush=True)
        best = stage_data(pool, log)
        print("stage noise", flush=True)
        best = stage_noise(pool, log, best)
        print("stage range", flush=True)
        ranges, best = stage_range(pool, log, best)
        print("stage arch", flush=True)
        best = stage_arch(pool, log, best, args.arch_generations, args.arch_popsize)
        print("stage ensemble", flush=True)
        ensemble = stage_ensemble(pool, log, best)
    print("stage physics", flush=True)
    physics = stage_physics()
    (HERE / "physics_dev.json").write_text(json.dumps(physics, indent=1) + "\n")
    size = ensemble_size(ensemble)
    print("stage alerts", flush=True)
    rules = stage_alerts(ensemble, size, args.workers)
    freeze(log, ensemble, size, rules, perf_counter() - started)


def ensemble_size(ensemble):
    sizes = ("ensemble_8", "ensemble_4", "ensemble_2", "ensemble_1")
    return max(sizes, key=lambda k: (round(ensemble[k]["objective"], 4), -int(k.split("_")[1])))


def freeze(log, ensemble, size, rules, seconds):
    n = int(size.split("_")[1])
    cfg = S.Config(**ensemble["cfg"])
    key = cell_key("ensemble", cfg, ensemble["spec"])
    files = {f"checkpoints/{key}_{s}.pt": hashlib.sha256((CKPT / f"{key}_{s}.pt").read_bytes()).hexdigest()
             for s in ensemble["seeds"][:n]}
    for path in CKPT.glob("*.pt"):
        if f"checkpoints/{path.name}" not in files:
            path.unlink()
    phys_name = max((k for k in rules if k != "gru"), key=lambda k: rules[k]["chosen"]["perturbed"]["q25"])
    phys = rules[phys_name]["chosen"]
    nodes, est = int(phys_name.split("_")[0][7:]), phys_name.split("_")[1]
    gru = rules["gru"]["chosen"]
    scaled = json.loads((EVO / "scaled-search" / "protocol.json").read_text())
    fair = json.loads((EVO / "fairness-test" / "protocol.json").read_text())
    in_range = [r["config"] for r in fair["trajectories"]]
    trajectories = [dict(id=f"final_{i}", config=c, n=320, seed=915100 + i) for i, c in enumerate(in_range)]
    trajectories += [dict(id=f"final_out_{i}", config=D.to_config(p), n=160, seed=915200 + i)
                     for i, p in enumerate(D.out_of_range_points())]
    pick = lambda r: {k: r[k] for k in ("threshold", "gap", "persistence")}
    protocol = dict(
        frozen_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        question="With every tunable part searched on development data, does the GRU differ from Direct Physics?",
        development=dict(seconds=seconds, cells=len(log.rows), chosen_training=ensemble["spec"],
                         gru_objective=gru["objective"], physics_objective=phys["objective"],
                         alert_rule_search="alert_search.json: grid at four caps, random rules, differential evolution; "
                                           "the chosen rule has the best lower-quartile objective when its settings are nudged",
                         physics_choice=phys_name),
        trajectories=trajectories,
        conditions=dict(nominal="sensor noise 10%", high_noise="sensor noise 25%",
                        bias="reported damping 5% high", drift="damping drifts from 90% to 110% over each trajectory"),
        primary="extended_gru minus extended_physics on the nine in-range settings at nominal noise: timely recall "
                "(percentage points) and uncredited alerts per 100 drive periods",
        secondary=["The same difference in each other condition and on the six out-of-range settings",
                   "Earlier rules rescored unchanged: scaled search and fairness test"],
        interval="95% percentile, 10000 paired trajectory bootstrap draws stratified by setting, seed 20261211",
        cap_uncredited_per_100_periods=5,
        gru=dict(cfg=asdict(cfg), training=ensemble["spec"], ensemble=n, checkpoints=files),
        physics=dict(nodes=nodes, estimator_sd=dict(est10=.10, est17=.175, est25=.25)[est]),
        scaled_gru=dict(cfg=scaled["winner"]["cfg"], checkpoints=scaled["winner"]["checkpoints"]),
        rules=dict(
            extended_gru=dict(score="extended_gru", **rule_fields(gru["rule"])),
            extended_physics=dict(score="extended_physics", **rule_fields(phys["rule"])),
            scaled_gru=dict(score="scaled_gru", **pick(scaled["rules"]["scaled_gru"])),
            physics_scaled=dict(score="physics", **pick(scaled["rules"]["physics_scaled"])),
            gru_tuned=dict(score="gru", **pick(fair["rules"]["gru_tuned"])),
            physics_tuned=dict(score="physics", **pick(fair["rules"]["physics_tuned"])),
        ),
        limits=["The nine in-range settings are the ones the earlier confirmation and fairness test used, with new seeds",
                "Out-of-range settings put one coordinate at 1.3 spreads from nominal, as in the earliest test design"],
        source_sha256={n: hashlib.sha256((HERE / n).read_bytes()).hexdigest() for n in ("data.py", "experiments.py", "alerts.py")},
    )
    (HERE / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    print("frozen", size, short(asdict(cfg)), ensemble["spec"], rule_fields(gru["rule"]), phys_name, rule_fields(phys["rule"]))


def rule_fields(rule):
    return {k: rule[k] for k in ("threshold", "gap", "alpha", "k", "n", "cooldown", "cap")}


if __name__ == "__main__":
    main()
