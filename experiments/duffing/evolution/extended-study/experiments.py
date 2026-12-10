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


# ------------------------------------------------------------------ rich alert rules
RICH_CAP = 4.


def light(dev):
    return {s: {k: dev[s][k] for k in ("available", "leads", "switch", "labels", "groups")} for s in dev}


def physics_sources():
    """Direct Physics scores of all nine variants on the development splits, and the shared row records."""
    sources, base = {}, None
    for est in ("est10", "est17", "est25"):
        dev = dev_sets(est)
        base = base or light(dev)
        for split in dev:
            assert np.array_equal(dev[split]["available"], base[split]["available"])
        for nodes in (16, 64, 256):
            sources[f"physics{nodes}_{est}"] = {k: unpack(v[f"physics{nodes}"], v).astype(np.float64) for k, v in dev.items()}
    return sources, base


def gru_probs(cfg, key, seeds):
    models = []
    for seed in seeds:
        m = S.Model(cfg)
        m.load_state_dict(torch.load(CKPT / f"{key}_{seed}.pt", weights_only=True))
        models.append(m.eval())
    return {k: np.mean([S.probability(m, rec) for m in models], axis=0) for k, rec in DEV.items()}


def light_init():
    global DEV
    torch.set_num_threads(1)
    DEV = dev_sets()


def rerank_job(args):
    """Score one trained cell (its seed ensemble) with the full rule family at a cap of 4."""
    key, cfg, seeds, label = args
    probs = gru_probs(S.Config(**cfg), key, seeds)
    out = A.search("gru", RICH_CAP, {"gru": probs}, light(DEV), fuzz=2000, de_iter=20, seed=941301)
    return key, label, dict(objective=out["best"]["objective"], rule=out["best"]["rule"], evaluated=out["evaluated"],
                            best_by_family={f: v["objective"] for f, v in out["best_by_family"].items()})


def cached_jobs(path, jobs, workers):
    done = json.loads(path.read_text()) if path.exists() else {}
    todo = [j for j in jobs if f"{j[0]}|{j[3]}" not in done]
    if todo:
        with mp.get_context("spawn").Pool(workers, initializer=light_init) as pool:
            for key, label, result in pool.imap_unordered(rerank_job, todo):
                done[f"{key}|{label}"] = result
                path.write_text(json.dumps(done, indent=1, allow_nan=False) + "\n")
                print(f"  rerank {label}: {result['objective']:.4f}", flush=True)
    return done


def stage_rerank(log, workers):
    """Re-rank every seed-ensemble cell of the data, noise, range and network stages with the full rule family."""
    cells = [r for r in log.rows if r["stage"] in ("data", "noise", "range", "arch_final") and not r.get("failed")]
    jobs = [(r["key"], r["cfg"], r["seeds"], f"{r['stage']}:{json.dumps(r['spec'], sort_keys=True)}:"
                                              f"{json.dumps(short(r['cfg']), sort_keys=True)}") for r in cells]
    done = cached_jobs(HERE / "rerank.json", jobs, workers)
    best = max(cells, key=lambda r: done[f"{r['key']}|{jobs[cells.index(r)][3]}"]["objective"])
    old = max(cells, key=lambda r: r["objective"])
    print(f"  rerank winner {best['stage']} {best['spec']} {short(best['cfg'])}; the earlier grid picked "
          f"{old['stage']} {old['spec']} {short(old['cfg'])}", flush=True)
    return best


def stage_ensemble_size(ensemble, workers):
    key = cell_key("ensemble", S.Config(**ensemble["cfg"]), ensemble["spec"])
    jobs = [(key, ensemble["cfg"], ensemble["seeds"][:n], f"ensemble_{n}") for n in (1, 2, 4, 8)]
    done = cached_jobs(HERE / "ensemble_size.json", jobs, workers)
    scores = {n: done[f"{key}|ensemble_{n}"]["objective"] for n in (1, 2, 4, 8)}
    size = max(scores, key=lambda n: (round(scores[n], 4), -n))
    print(f"  ensemble size {size}: {scores}", flush=True)
    return size


def alert_job(task):
    method, cap, gru_path, seed = task
    sources, base = physics_sources()
    with np.load(gru_path) as f:
        sources["gru"] = {k: f[k] for k in f.files}
    start = perf_counter()
    out = A.search(method, cap, sources, base, fuzz=6000, de_iter=60, top=30, shakes=100, resamples=50,
                   lead_floor=A.LEAD_FLOOR if cap == RICH_CAP else None, seed=seed)
    out["seconds"] = perf_counter() - start
    c = out["chosen"]
    print(f"  alerts {method} cap {cap:g}: {out['evaluated']} rules, chosen {c['objective']:.4f} "
          f"(nudged q25 {c['nudged']['q25']:.4f}; wins {out['resampling']['chosen_wins']}/50 resamples) "
          f"select {c['rule']['select']['hits']}/{c['rule']['select']['events']} "
          f"alerts {c['rule']['select']['uncredited_per100']:.2f} lead {c['rule']['select']['median_lead']} "
          f"[{out['seconds']:.0f}s]", flush=True)
    return f"{method}_cap{cap:g}", out


def stage_alerts(gru_path, workers):
    path = HERE / "alert_search.json"
    done = json.loads(path.read_text()) if path.exists() else {}
    tasks = [(m, cap, str(gru_path), 941400 + 10 * i + j) for i, m in enumerate(("gru", "physics", "combined"))
             for j, cap in enumerate(A.CAPS) if f"{m}_cap{cap:g}" not in done]
    if tasks:
        with mp.get_context("spawn").Pool(workers) as pool:
            for name, out in pool.imap_unordered(alert_job, tasks):
                done[name] = out
                path.write_text(json.dumps(done, indent=1, allow_nan=False) + "\n")
    return done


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
        _, best = stage_range(pool, log, best)
        print("stage arch", flush=True)
        stage_arch(pool, log, best, args.arch_generations, args.arch_popsize)
    print("stage rerank", flush=True)
    best = stage_rerank(log, args.workers)
    with mp.get_context("spawn").Pool(args.workers, initializer=worker_init) as pool:
        print("stage ensemble", flush=True)
        ensemble = stage_ensemble(pool, log, best)
    print("stage ensemble size", flush=True)
    size = stage_ensemble_size(ensemble, args.workers)
    print("stage physics", flush=True)
    physics = stage_physics()
    (HERE / "physics_dev.json").write_text(json.dumps(physics, indent=1) + "\n")
    key = cell_key("ensemble", S.Config(**ensemble["cfg"]), ensemble["spec"])
    probs = gru_probs(S.Config(**ensemble["cfg"]), key, ensemble["seeds"][:size])
    gru_path = D.CACHE / "alert_gru_probs.npz"
    np.savez(gru_path, **probs)
    print("stage alerts", flush=True)
    rules = stage_alerts(gru_path, args.workers)
    freeze(log, ensemble, size, rules, perf_counter() - started)


def rule_fields(info):
    return {k: info[k] for k in (*A.KEYS, "threshold") if k in info}


def freeze(log, ensemble, size, rules, seconds):
    cfg = S.Config(**ensemble["cfg"])
    key = cell_key("ensemble", cfg, ensemble["spec"])
    files = {f"checkpoints/{key}_{s}.pt": hashlib.sha256((CKPT / f"{key}_{s}.pt").read_bytes()).hexdigest()
             for s in ensemble["seeds"][:size]}
    for path in CKPT.glob("*.pt"):
        if f"checkpoints/{path.name}" not in files:
            path.unlink()
    frozen = {}
    for m in ("gru", "physics", "combined"):
        for cap in A.CAPS:
            frozen[f"{m}_cap{cap:g}"] = rule_fields(rules[f"{m}_cap{cap:g}"]["chosen"]["rule"])
        lead = rules[f"{m}_cap{RICH_CAP:g}"].get("lead_protected")
        if lead:
            frozen[f"{m}_cap{RICH_CAP:g}_lead{A.LEAD_FLOOR}"] = rule_fields(lead["rule"])
    scaled = json.loads((EVO / "scaled-search" / "protocol.json").read_text())
    fair = json.loads((EVO / "fairness-test" / "protocol.json").read_text())
    pick = lambda r: {k: r[k] for k in ("threshold", "gap", "persistence")}
    frozen.update(
        scaled_gru=dict(source="scaled_gru", **pick(scaled["rules"]["scaled_gru"])),
        physics_scaled=dict(source="physics64_est10", **pick(scaled["rules"]["physics_scaled"])),
        gru_tuned=dict(source="archived_gru", **pick(fair["rules"]["gru_tuned"])),
        physics_tuned=dict(source="physics64_est10", **pick(fair["rules"]["physics_tuned"])))
    in_range = [r["config"] for r in fair["trajectories"]]
    trajectories = [dict(id=f"final_{i}", config=c, n=320, seed=915100 + i) for i, c in enumerate(in_range)]
    trajectories += [dict(id=f"final_out_{i}", config=D.to_config(p), n=160, seed=915200 + i)
                     for i, p in enumerate(D.out_of_range_points())]
    protocol = dict(
        version=2,
        frozen_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        question="At the same false-alert cap, with every tunable part searched on development data, does the GRU "
                 "differ from Direct Physics, and does combining the two scores help?",
        development=dict(seconds=seconds, cells=len(log.rows), chosen_training=ensemble["spec"], ensemble_size=size,
                         files=["results.jsonl", "rerank.json", "ensemble_size.json", "physics_dev.json",
                                "alert_search.json"]),
        trajectories=trajectories,
        conditions=dict(nominal="sensor noise 10%", high_noise="sensor noise 25%",
                        bias="reported damping 5% high", drift="damping drifts from 90% to 110% over each trajectory"),
        primary=dict(comparison="gru_cap4 - physics_cap4", condition="nominal/in",
                     description="gru_cap4 minus physics_cap4 on the nine in-range settings at nominal noise: timely "
                                 "recall (percentage points) and uncredited alerts per 100 drive periods"),
        criteria=["The GRU gives more timely warnings only if the whole recall interval of the primary comparison is "
                  "above 0, and fewer only if the whole interval is below 0",
                  "The GRU gives fewer uncredited alerts only if the whole alert-rate interval is below 0, and more "
                  "only if the whole interval is above 0",
                  "An interval containing 0 is reported as no clear difference, not as equivalence",
                  "The conclusion rests on the primary comparison only"],
        exploratory=["Every other comparison, condition and part is exploratory: the same difference at caps 2, 3 "
                     "and 5; the lead-protected rules; combined minus GRU and minus physics at each cap; the "
                     "high-noise, bias and drift conditions; the out-of-range settings; the earlier rules",
                     "There are more than 100 exploratory intervals and none is adjusted for multiple comparisons, "
                     "so some will exclude 0 by chance; they describe the results and do not support claims",
                     "Diagnostic, chosen on test data: recall against uncredited alerts as the threshold is swept "
                     "with the cap-4 rule shape fixed, and recall at matched alert rates 2, 2.5, 3, 4 and 5"],
        review="run_all.sh stops after this freeze. final_test.py runs only with --confirm set to the SHA-256 of "
               "this file, after a person has read it",
        interval="95% percentile, 10000 paired trajectory bootstrap draws stratified by setting, seed 20261211",
        cap_uncredited_per_100_periods=5,
        gru=dict(cfg=asdict(cfg), training=ensemble["spec"], ensemble=size, checkpoints=files),
        scaled_gru=dict(cfg=scaled["winner"]["cfg"], checkpoints=scaled["winner"]["checkpoints"]),
        rules=frozen,
        limits=["The nine in-range settings are the ones the earlier confirmation and fairness test used, with new seeds",
                "The six out-of-range test settings are the same six settings as the development split dev_out "
                "(data.out_of_range_points, one coordinate at 1.3 spreads from nominal), with new seeds. Results on "
                "dev_out were seen during development (the range stage reported them), but the objective did not use them",
                "The network search inside the arch stage ranked settings with the earlier start/stop grid; "
                "its finalists and all other trained cells were re-ranked with the full rule family",
                "Development was adaptive: the code changed during the run after development results had been seen, "
                "for example the fixed caps after a trial physics rule reached a higher objective at a cap of 5. "
                "No change used test data",
                "Tuning effort was unequal: the GRU had data size, noise mix, setting range, network and ensemble "
                "searches; Direct Physics had only its forecast count, assumed sensor noise and the alert rule"],
        planned_checks=["Retrain the frozen GRU's first seed from scratch in a new process and compare its development "
                        "probabilities with the frozen checkpoint",
                        "Rescore the final test from the saved scores with an independent implementation of the "
                        "alert counting"],
        source_sha256={n: hashlib.sha256((HERE / n).read_bytes()).hexdigest()
                       for n in ("data.py", "experiments.py", "alerts.py")},
    )
    (HERE / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    print("frozen", size, short(asdict(cfg)), ensemble["spec"])
    for name, r in frozen.items():
        print(f"  {name}: {r}")


if __name__ == "__main__":
    main()
